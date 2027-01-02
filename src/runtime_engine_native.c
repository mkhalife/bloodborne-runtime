/* Native ARM64 replacements for verified hot engine functions:
 *
 *   0x26adb90 (0x22d B,  557 B): CG::ResourceBinder::uploadConstants
 *     Calls alloc_bucket_core directly when 0x26addc0 is verified (else bbcpu_call_abi_cpu) and
 *     runtime_guest_memcpy directly when enabled (else 0x2bbe578 PLT stub), and bridges
 *     0x26adf50 (grow/rehash) and 0x26ae700 (alloc_slot) via bbcpu_call_abi_cpu.
 *
 *   0x0bb2dc0 (0x1ff B,  511 B): Yebis GPUPostEffect depth conversion wrapper
 *     Calls 0xbdbe90 directly in C when hash-verified (else via bbcpu_call_full), and
 *     bridges assertion logger 0x2bbf178 via bb_guest_call_abi2.
 *
 *   0x0bdbe90 (0x413 B, 1043 B): Yebis GPUPostEffect::GetDepthConversionFactor
 *     Bridges dirty-cache recompute 0xbdb120 via bb_guest_call_abi1 and assertion logger
 *     0x2bbf178 via bb_guest_call_abi2.
 *
 *   0x0e4a6b0 (0x0c1 B,  193 B): Frustum::testPlane
 *     Pure SIMD/FP leaf kernel (zero guest calls).
 *
 *   0x0eddff0 (0x05a B,   90 B): FD4::MaterialParameters::applyTextures
 *     Inlines verified leaf helper 0xedfb60 (0x055 B, 85 B); zero guest calls.
 *
 *   0x2168a20 (0x137 B,  311 B): CG::GraphicsContext::updateConstantBuffer
 *     Calls upload_constants_core directly when bind[0x3b] & 4 (falls back to
 *     bbcpu_call_abi_cpu if 0x26adb90 is unverified); bridges 0x26d1eb0, 0x26d2110, 0x26b35e0,
 *     0x26b3560, and 0x26af700 via bbcpu_call_abi_cpu.
 *
 *   0x2288250 (0x060 B,   96 B): OcclusionNode::markChildrenInvisible
 *     Pure recursive leaf kernel (zero guest calls).
 *
 *   0x2287920 (0x694 B, 1684 B): OcclusionNode::updateQueryState
 *     Inlines verified helpers 0x2288250, 0x2287fc0 (0x166 B), and 0x22882b0 (0x090 B), plus
 *     the fast path of verified 0x2286bf0 (0x0da B); bridges slow-path vector growth 0x2286bf0
 *     and query release 0xec6920 via bb_guest_call2.
 *
 *   0x21880a0 (0x581 B, 1409 B): FD4::GparamBlendWorker
 *     Inlines verified helper 0x0e43610 (0x34 B) and eliminates 3x ldiv PLT calls across
 *     Dinkumware unordered_map lookups; devirtualizes 7 verified vtable[0x88] lerp leaves
 *     (0x2921df0, 0x291d5b0, 0x29235e0, 0x2920780, 0x29262f0, 0x2924c80, 0x2926e50), falling
 *     back to bbcpu_call_full for any unknown or unverified target.
 *
 *   0x26addc0 (0x189 B,  393 B): CG::ResourceBinder::allocBucket
 *     Pure C free-list allocator; bridges slow-path refill 0x26a9d50 and flush 0x26aa860 via
 *     bbcpu_call_abi_cpu.
 *
 *   0x22928a0 (0x0f7 B,  247 B): Frustum::testAABB
 *     Pure NEON SIMD leaf kernel (zero guest calls).
 *
 *   0x22e7140 (0x2fc B,  764 B): FD4::GparamTable::lookupEntry
 *     Pure leaf kernel eliminating 4x ldiv PLT calls (zero guest calls).
 *
 *   0x0ec9ec0 (0x079 B,  121 B): CG::CullVolume::testSphere
 *     Pure NEON SIMD leaf kernel (zero guest calls); exact mulps + 2x haddps dot order.
 *
 *   0x0ec9000 (0x34b B,  843 B): CG::CullVolume::testBox
 *     Pure NEON SIMD leaf kernel (zero guest calls); exact cmpltps rejects, 8-corner re-bound,
 *     2x haddps reduction order, and 0.0f - r signed-zero preservation.
 *
 *   0x2712bb0 (0x048 B,   72 B): ParamTable::lookupU32 (inlines verified tail 0x2714040)
 *     16-wide NEON u32 key scan returning first match + leaf getter (zero guest calls).
 *
 *   0x2712ac0 (0x047 B,   71 B): ParamTable::lookupPtr3 (inlines verified tail 0x2713f70)
 *     16-wide NEON u32 key scan returning first match + leaf getter with 32-bit zero-extended
 *     offset*stride products (zero guest calls).
 *
 *   0x0fe68f0 (0x0b1 B,  177 B): FD4::ResRepository::find
 *     UTF-16 *0x89 tolower/slash hash + bucket chain walk calling verified ResName::equals.
 *
 *   0x29b46f0 (0x170 B,  368 B): FD4::ResName::equals
 *     Dirty-flag hash caching + MSVC SSO std::wstring handling + normalized UTF-16 comparison.
 *
 *   0x1399bf0 (0x0f7 B,  247 B): Sprj::EventFlagManager::getFlag
 *     Singleton check (cold 0x20b55b0 assert via bbcpu_call_abi_cpu) + Dinkumware RB-tree +
 *     bit-array lookup with exact 32-bit unsigned multiply wrap.
 *
 *   0x227b120 (0x060 B,   96 B): 13-bucket hash-set scan
 *     NEON 2-wide u64 scan; direct _rc tail-transfer on hit (leaving return address untouched)
 *     and bbcpu_call_abi on ABI path.
 *
 *   0x21692e0 (0x08f B,  143 B): CG::GraphicsContext::setPixelTextures
 *   0x2168f60 (0x08f B,  143 B): CG::GraphicsContext::setDomainTextures
 *     Branchless 128-bit dirty-mask OR matching exact x86 sar/andn/shl semantics.
 *
 *   0x0e557f0 (0x46e B, 1134 B): FD4::MaterialTextures::bindOverride
 *   0x0e553b0 (0x43e B, 1086 B): FD4::MaterialTextures::bind
 *     Binds PS/DS textures, optional override lookup, UV transform CB upload, and optional
 *     fast-path dispatch through verified wrapper getters (0x1d84520, 0x21cd8e0).
 *
 *   0x227e230 (0x243 B,  579 B): FD4::SceneNode::collect
 *     Early-outs, occlusion/frustum checks, serial or parallel child dispatch (0x21b6f10),
 *     and item collection.
 *
 *   0x2169370 (0x061 B,   97 B): CG::GraphicsContext::setPixelConstantBuffers
 *   0x2168ff0 (0x061 B,   97 B): CG::GraphicsContext::setDomainConstantBuffers
 *   0x2168d90 (0x061 B,   97 B): CG::GraphicsContext::setVertexConstantBuffers
 *     Dirty-mask OR + safe split 32-bit __atomic_fetch_or on 4-byte-aligned cb+0x44 / cb+0x48
 *     so ARM64 ldsetal never faults on 4-byte alignment.
 *
 *   0x20afb90 (0x627 B, 1575 B): DL::Geom::intersectAABB_OBB
 *     15-axis SAT NEON leaf matching exact vhaddps reduction order and NaN semantics.
 *
 *   0x2085a60 (0x2ec B,  748 B): DLRegularHeap::allocAligned
 *     Segregated free-list bitmap allocator (tail-calls alloc when align <= 16).
 *
 *   0x2085730 (0x164 B,  356 B): DLRegularHeap::alloc
 *     Exact rounding, bucket selection, split, and boundary-tag bits (bit 0 used, bit 1 prev_used).
 *
 *   0x20858a0 (0x1bd B,  445 B): DLRegularHeap::free
 *     NULL no-op, prev/next coalescing, bucket re-insert; cold assert 0x20b55b0 via bbcpu_call_abi_cpu.
 *
 *   0x20bc120 (0xab0 B, 2736 B): std::sort (Dinkumware introsort on 16B {int64_t; uint64_t;} pairs)
 *     Exact thresholds (<=32 insertion, ideal<=0 heapsort, (last-1)-first>=41 ninther).
 *
 *   0x207ee80 (0x004 B,    4 B): DL::PthreadMutex::isInitialized
 *   0x292a920 (0x003 B,    3 B): return 0 leaf
 *   0x292a8e0 (0x001 B,    1 B): empty void leaf
 *
 *   0x26cfcf0 (0x5d2 B, 1490 B): CG::ResourceBinder::commitVertexBuffers
 *     Inlines verified GNM V# bitfield setters (0x1071180, 0x1070710, 0x1070730, 0x10707b0,
 *     0x10710c0), calls alloc_bucket_core & runtime_guest_memcpy directly, bridges cold
 *     0x26d0ff0 and 0x10761a0/0x1076390 via bbcpu_call_abi_cpu.
 *
 *   0x207ee90 (0x0e2 B,  226 B): DL::LightMutex::lock
 *   0x207f070 (0x07c B,  124 B): DL::LightMutex::unlock
 *     Fast-paths vtable[2] == image_base + 0x207ee80 and calls host scePthreadMutexLock /
 *     scePthreadMutexUnlock resolved via runtime_mutex_resolve directly; bridges non-standard
 *     vtables and cold DL::assertFailed (0x20b55b0) via bbcpu_call_abi_cpu.
 *
 *   0x21c4200 (0x047 B,   71 B): FD4::MaterialParameters::hasX
 *   0x21c41a0 (0x052 B,   82 B): FD4::MaterialParameters::end
 *     Inline-skips verified 0x292a920 (returns 0) and 0x292a8e0 (nop); bridges any other
 *     vtable target via bbcpu_call_abi_cpu.
 *
 *   0x207b720 (0x152 B,  338 B): DL::Heap::ofPointer
 *     Accepts both raw eboot.elf (0x64) and post-patch_fs_loads (0x65) FNV-1a hashes. Reads
 *     cpu->tcb (offset 0x2a8) in _rc for the TLS MRU cache hit; uses host rwlock rdlock/unlock
 *     resolved via runtime_rwlock_resolve on miss; bridges cold init (0x207bbf0) and table miss
 *     (0x207fa50) via bbcpu_call_abi_cpu.
 *
 *   0x26ae840 (0x0c0 B,  192 B): CG::ResourceMap::find (pure leaf)
 *   0x26d04e0 (0x174 B,  372 B): CG::ResourceBinder::bindGraphicsStage (pure leaf, ctzll loops)
 *   0x268f210 (0x043 B,   67 B): Buffer/Array Zero-Clear (memset)
 *   0x26d1f80 (0x182 B,  386 B): CG::OutputMergerState::applyClearColors (inlines 0x2164ed0 table)
 *   0x12ec5a0 (0x0bf B,  191 B): Linked-list flag query (pure leaf)
 *   0x0f89b60 (0x054 B,   84 B): Strided 0x88-byte vector lookup (pure leaf)
 *   0x20e77f0 (0x0fd B,  253 B): DL::vsnprintf wide-string emitter (inline UTF-16 length)
 *   0x20e2ff0 (0x2f4 B,  756 B): DL::Encoding::multibyteToWideLength (calls strlen if len == 0)
 *
 * Intentionally NOT replaced (per soundness rule):
 *   0x1d6f9d0 (0x70c B, 1804 B): FD4::ModelInstance::submit
 *     - Calls 0x224df10 with 9 arguments (6 GPR + 3 stack args + xmm0), which cannot be
 *       forwarded through bb_guest_call* or bbcpu_call_full without manual guest stack frame
 *       manipulation into bbcpu internals.
 *     - Contains two indirect virtual calls whose full side-effect contracts are not fixed in
 *       the disassembly (`call [rax]` at 0x1d6fdfe and `call [rax+0x18]` in an RB-tree walk at
 *       0x1d6fe5a).
 *
 *   0x21c8c50 (0xc46 B, 3142 B): CG::SkinningBuffer::update
 *     - Not limited to 0x2168a20 + 0x261a1b0: also performs 3 indirect virtual calls through a
 *       TLS frame allocator (`fs:[0] + [0x53e4658] + 0xc8`, fallback `[0x5540688]`) for temp
 *       alloc (`[rax+0x58]`) and tail-jump free (`[rax+0x70]`).
 *     - Reads uninitialized `ecx` (`mov ecx, ecx` at 0x21c8cba) when `[rsi + 0x2093] == 0`.
 *     - Contains a full 4x4 cofactor/adjugate inverse loop (0x21c8df0..0x21c906b) with `-0.0`
 *       lane sign masks (0x4920c80) whose edge behavior on singular/NaN matrices is high-risk.
 *
 * All 46 installed functions (and their verified inlined helpers/leaves) except DL::Heap::ofPointer
 * (which accepts both raw and post-patch_fs_loads hashes) have zero fs-relative TLS loads, so raw
 * eboot.elf and post-patch_fs_loads FNV-1a 64-bit hashes match.
 * FP contraction is disabled (STDC FP_CONTRACT OFF) so mul+add/sub never fuse (0 ULP vs guest).
 *
 * Opt-out env var: BB_NATIVE_ENGINE=0 leaves all functions to the game's code (default enabled). */
#include "runtime.h"
#include "cpu/bbcpu.h"

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#pragma STDC FP_CONTRACT OFF
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#ifdef BB_HAVE_BBCPU
enum {
    ENG_UPLOAD_CONST_OFFSET = 0x26adb90u,
    ENG_UPLOAD_CONST_SIZE = 0x22du, /* 557 bytes (ends at 0x26addbc call __stack_chk_fail) */

    ENG_UPLOAD_ALLOC_BUCKET_OFFSET = 0x26addc0u,
    ENG_UPLOAD_MEMCPY_PLT_OFFSET = 0x2bbe578u,
    ENG_UPLOAD_GROW_OFFSET = 0x26adf50u,
    ENG_UPLOAD_ALLOC_SLOT_OFFSET = 0x26ae700u,

    ENG_YEBIS_WRAP_OFFSET = 0x0bb2dc0u,
    ENG_YEBIS_WRAP_SIZE = 0x1ffu, /* 511 bytes (ends at 0xbb2fbe jmp) */

    ENG_YEBIS_FACTOR_OFFSET = 0x0bdbe90u,
    ENG_YEBIS_FACTOR_SIZE = 0x413u, /* 1043 bytes (ends at 0xbdc2a2 ret) */

    ENG_YEBIS_GLOBAL_PTR_OFFSET = 0x5465ed0u,
    ENG_YEBIS_UPDATE_DIRTY_OFFSET = 0x0bdb120u,
    ENG_YEBIS_ASSERT_PLT_OFFSET = 0x2bbf178u,

    ENG_STR_IS_DEPTH_SRC_OFFSET = 0x47fe9d8u,
    ENG_STR_IS_DEPTH_FUNC_OFFSET = 0x47fea3fu,
    ENG_STR_GET_FACTOR_FUNC_OFFSET = 0x480b8e9u,
    ENG_STR_ASSERT_OUT_NULL_OFFSET = 0x480b875u,
    ENG_STR_ASSERT_SRC_VIEW_OFFSET = 0x480b902u,
    ENG_STR_ASSERT_DST_VIEW_OFFSET = 0x480b98fu,
    ENG_STR_ASSERT_SRC_RANGE_OFFSET = 0x480ba1cu,
    ENG_STR_ASSERT_DST_RANGE_OFFSET = 0x480bac6u,
    ENG_STR_ASSERT_INV_SRC_OFFSET = 0x480bb70u,
    ENG_STR_ASSERT_INV_DST_OFFSET = 0x480bbedu,
    ENG_STR_ASSERT_SCALE_ZERO_OFFSET = 0x480bc6au,
    ENG_STR_ASSERT_BASE_DIST_OFFSET = 0x480bce2u,
    ENG_STR_ASSERT_SCALE_OFF_OFFSET = 0x480bd6au,

    ENG_FRUSTUM_TEST_OFFSET = 0x0e4a6b0u,
    ENG_FRUSTUM_TEST_SIZE = 0x0c1u, /* 193 bytes (ends at 0xe4a770 ret) */

    ENG_MAT_APPLY_TEX_OFFSET = 0x0eddff0u,
    ENG_MAT_APPLY_TEX_SIZE = 0x05au, /* 90 bytes (ends at 0xede049 ret) */
    ENG_MAT_APPLY_TEX_ONE_OFFSET = 0x0edfb60u,
    ENG_MAT_APPLY_TEX_ONE_SIZE = 0x055u, /* 85 bytes (inlined helper, ends at 0xedfbb4 ret) */

    ENG_UPDATE_CB_OFFSET = 0x2168a20u,
    ENG_UPDATE_CB_SIZE = 0x137u, /* 311 bytes (ends at 0x2168b55 jmp) */
    ENG_UPDATE_CB_FLAG20_OFFSET = 0x26d1eb0u,
    ENG_UPDATE_CB_FLAG40_OFFSET = 0x26d2110u,
    ENG_UPDATE_CB_KIND234_OFFSET = 0x26b35e0u,
    ENG_UPDATE_CB_KIND1_OFFSET = 0x26b3560u,
    ENG_UPDATE_CB_FLUSH_OFFSET = 0x26af700u,

    ENG_OCC_UPDATE_OFFSET = 0x2287920u,
    ENG_OCC_UPDATE_SIZE = 0x694u, /* 1684 bytes (includes jump table at 0x2287f98..0x2287fb3) */
    ENG_OCC_MARK_INVIS_OFFSET = 0x2288250u,
    ENG_OCC_MARK_INVIS_SIZE = 0x060u, /* 96 bytes (ends at 0x22882af ret) */
    ENG_OCC_MARK_VIS_OFFSET = 0x2287fc0u,
    ENG_OCC_MARK_VIS_SIZE = 0x166u, /* 358 bytes (inlined helper) */
    ENG_OCC_MARK_STATE6_OFFSET = 0x22882b0u,
    ENG_OCC_MARK_STATE6_SIZE = 0x090u, /* 144 bytes (inlined helper) */
    ENG_OCC_PUSH_BACK_OFFSET = 0x2286bf0u,
    ENG_OCC_PUSH_BACK_SIZE = 0x0dau, /* 218 bytes (fast path inlined, slow path bridged) */
    ENG_OCC_RELEASE_QUERY_OFFSET = 0x0ec6920u,
    ENG_OCC_GLOBAL_S3_THRESH_OFFSET = 0x513ad30u,
    ENG_OCC_GLOBAL_FRAME_OFFSET = 0x513ad40u,
    ENG_OCC_GLOBAL_TS_THRESH_OFFSET = 0x513ad50u,

    ENG_GPARAM_BLEND_OFFSET = 0x21880a0u,
    ENG_GPARAM_BLEND_SIZE = 0x581u, /* 1409 bytes (ends at 0x2188620 call throw) */
    ENG_GPARAM_ARRAY_HELPER_OFFSET = 0x0e43610u,
    ENG_GPARAM_ARRAY_HELPER_SIZE = 0x034u, /* 52 bytes (ends at 0xe43643 ret) */
    ENG_GPARAM_OOB_THROW_OFFSET = 0x2bbf1a8u,
    ENG_STR_BAD_VEC_SUBSCRIPT_OFFSET = 0x494088au,

    ENG_LERP_F32_OFFSET = 0x2921df0u,
    ENG_LERP_F32_SIZE = 0x066u,
    ENG_LERP_F4_OFFSET = 0x291d5b0u,
    ENG_LERP_F4_SIZE = 0x070u,
    ENG_LERP_U32_OFFSET = 0x29235e0u,
    ENG_LERP_U32_SIZE = 0x06fu,
    ENG_LERP_U8_COPY_OFFSET = 0x2920780u,
    ENG_LERP_U8_COPY_SIZE = 0x029u,
    ENG_LERP_I32_OFFSET = 0x29262f0u,
    ENG_LERP_I32_SIZE = 0x065u,
    ENG_LERP_U8_OFFSET = 0x2924c80u,
    ENG_LERP_U8_SIZE = 0x06eu,
    ENG_LERP_I16_OFFSET = 0x2926e50u,
    ENG_LERP_I16_SIZE = 0x070u,

    ENG_ALLOC_BUCKET_OFFSET = 0x26addc0u,
    ENG_ALLOC_BUCKET_SIZE = 0x189u, /* 393 bytes (ends at 0x26adf48 ret) */
    ENG_ALLOC_REFILL_OFFSET = 0x26a9d50u,
    ENG_ALLOC_FLUSH_OFFSET = 0x26aa860u,

    ENG_FRUSTUM_AABB_OFFSET = 0x22928a0u,
    ENG_FRUSTUM_AABB_SIZE = 0x0f7u, /* 247 bytes (ends at 0x2292996 ret) */

    ENG_GPARAM_LOOKUP_OFFSET = 0x22e7140u,
    ENG_GPARAM_LOOKUP_SIZE = 0x2fcu, /* 764 bytes (ends at 0x22e743b ret) */

    ENG_CULL_SPHERE_OFFSET = 0x0ec9ec0u,
    ENG_CULL_SPHERE_SIZE = 0x079u, /* 121 bytes (ends at 0xec9f38 ret) */

    ENG_CULL_BOX_OFFSET = 0x0ec9000u,
    ENG_CULL_BOX_SIZE = 0x34bu, /* 843 bytes (ends at 0xec934a ret) */

    ENG_PARAM_LOOKUP_U32_OFFSET = 0x2712bb0u,
    ENG_PARAM_LOOKUP_U32_SIZE = 0x048u, /* 72 bytes (tail jmp 0x2714040) */
    ENG_PARAM_GET_U32_OFFSET = 0x2714040u,
    ENG_PARAM_GET_U32_SIZE = 0x028u, /* 40 bytes */

    ENG_PARAM_LOOKUP_PTR3_OFFSET = 0x2712ac0u,
    ENG_PARAM_LOOKUP_PTR3_SIZE = 0x047u, /* 71 bytes (tail jmp 0x2713f70) */
    ENG_PARAM_GET_PTR3_OFFSET = 0x2713f70u,
    ENG_PARAM_GET_PTR3_SIZE = 0x05cu, /* 92 bytes */

    ENG_FD4_RESREPO_FIND_OFFSET = 0x0fe68f0u,
    ENG_FD4_RESREPO_FIND_SIZE = 0x0b1u, /* 177 bytes */
    ENG_FD4_RESNAME_EQUALS_OFFSET = 0x29b46f0u,
    ENG_FD4_RESNAME_EQUALS_SIZE = 0x170u, /* 368 bytes */

    ENG_EVENT_FLAG_GET_OFFSET = 0x1399bf0u,
    ENG_EVENT_FLAG_GET_SIZE = 0x0f7u, /* 247 bytes */
    ENG_EVENT_FLAG_SLOT_OFFSET = 0x553b100u,
    ENG_EVENT_FLAG_ASSERT_OFFSET = 0x20b55b0u,
    ENG_STR_EF_FILE_OFFSET = 0x493b369u,
    ENG_STR_EF_FMT_OFFSET = 0x493b3bdu,
    ENG_STR_EF_NAME_OFFSET = 0x493b19au,

    ENG_HASHSET13_SCAN_OFFSET = 0x227b120u,
    ENG_HASHSET13_SCAN_SIZE = 0x060u, /* 96 bytes */

    ENG_SET_PIXEL_TEX_OFFSET = 0x21692e0u,
    ENG_SET_PIXEL_TEX_SIZE = 0x08fu, /* 143 bytes */
    ENG_SET_DOMAIN_TEX_OFFSET = 0x2168f60u,
    ENG_SET_DOMAIN_TEX_SIZE = 0x08fu, /* 143 bytes */
    ENG_MAT_TEX_APPLY_OV_OFFSET = 0x0e557f0u,
    ENG_MAT_TEX_APPLY_OV_SIZE = 0x46eu, /* 1134 bytes */
    ENG_MAT_TEX_APPLY_OFFSET = 0x0e553b0u,
    ENG_MAT_TEX_APPLY_SIZE = 0x43eu, /* 1086 bytes */
    ENG_SCENE_NODE_COLLECT_OFFSET = 0x227e230u,
    ENG_SCENE_NODE_COLLECT_SIZE = 0x243u, /* 579 bytes */
    ENG_SCENE_NODE_JOB_VT_OFFSET = 0x5360ea0u,
    ENG_SCENE_NODE_PAR_DISPATCH_OFFSET = 0x21b6f10u,
    ENG_SCENE_NODE_G1_OFFSET = 0x513ad18u,
    ENG_SCENE_NODE_G2_OFFSET = 0x513ad1bu,
    ENG_SCENE_NODE_G3_OFFSET = 0x5540dd3u,
    ENG_WRAP_GETTER_A_OFFSET = 0x1d84520u,
    ENG_WRAP_GETTER_A_SIZE = 0x012u, /* 18 bytes */
    ENG_WRAP_GETTER_B_OFFSET = 0x21cd8e0u,
    ENG_WRAP_GETTER_B_SIZE = 0x010u, /* 16 bytes */
    ENG_SET_PIXEL_CB_OFFSET = 0x2169370u,
    ENG_SET_PIXEL_CB_SIZE = 0x061u, /* 97 bytes */
    ENG_SET_DOMAIN_CB_OFFSET = 0x2168ff0u,
    ENG_SET_DOMAIN_CB_SIZE = 0x061u, /* 97 bytes */
    ENG_SET_VERTEX_CB_OFFSET = 0x2168d90u,
    ENG_SET_VERTEX_CB_SIZE = 0x061u, /* 97 bytes */

    ENG_AABB_OBB_INTERSECT_OFFSET = 0x20afb90u,
    ENG_AABB_OBB_INTERSECT_SIZE = 0x627u, /* 1575 bytes */

    ENG_DLHEAP_ALLOC_OFFSET = 0x2085730u,
    ENG_DLHEAP_ALLOC_SIZE = 0x164u, /* 356 bytes */
    ENG_DLHEAP_FREE_OFFSET = 0x20858a0u,
    ENG_DLHEAP_FREE_SIZE = 0x1bdu, /* 445 bytes */
    ENG_DLHEAP_ALLOC_ALIGNED_OFFSET = 0x2085a60u,
    ENG_DLHEAP_ALLOC_ALIGNED_SIZE = 0x2ecu, /* 748 bytes */
    ENG_STR_DLHEAP_FILE_OFFSET = 0x493c6d4u,
    ENG_STR_DLHEAP_OOB_FMT_OFFSET = 0x493c738u,
    ENG_STR_DLHEAP_BAD_FMT_OFFSET = 0x493cc44u,

    ENG_STD_SORT_PAIR16_OFFSET = 0x20bc120u,
    ENG_STD_SORT_PAIR16_SIZE = 0xab0u, /* 2736 bytes */

    ENG_MUTEX_IS_INIT_OFFSET = 0x207ee80u,
    ENG_MUTEX_IS_INIT_SIZE = 0x004u, /* 4 bytes */
    ENG_RET0_LEAF_OFFSET = 0x292a920u,
    ENG_RET0_LEAF_SIZE = 0x003u, /* 3 bytes */
    ENG_NOP_LEAF_OFFSET = 0x292a8e0u,
    ENG_NOP_LEAF_SIZE = 0x001u, /* 1 byte */

    ENG_COMMIT_VB_OFFSET = 0x26cfcf0u,
    ENG_COMMIT_VB_SIZE = 0x5d2u, /* 1490 bytes */
    ENG_COMMIT_VB_FALLBACK_OFFSET = 0x26d0ff0u,
    ENG_GNM_GET_BASE_OFFSET = 0x1071180u,
    ENG_GNM_GET_BASE_SIZE = 0x014u, /* 20 bytes */
    ENG_GNM_SET_BASE_OFFSET = 0x1070710u,
    ENG_GNM_SET_BASE_SIZE = 0x01au, /* 26 bytes */
    ENG_GNM_SET_STRIDE_OFFSET = 0x1070730u,
    ENG_GNM_SET_STRIDE_SIZE = 0x017u, /* 23 bytes */
    ENG_GNM_SET_NUM_ELEM_OFFSET = 0x10707b0u,
    ENG_GNM_SET_NUM_ELEM_SIZE = 0x004u, /* 4 bytes */
    ENG_GNM_SET_MEM_TYPE_OFFSET = 0x10710c0u,
    ENG_GNM_SET_MEM_TYPE_SIZE = 0x045u, /* 69 bytes */
    ENG_GNM_SET_VSH_SHARP_OFFSET = 0x10761a0u,
    ENG_GNM_SET_PTR_USER_OFFSET = 0x1076390u,

    ENG_LIGHT_MUTEX_LOCK_OFFSET = 0x207ee90u,
    ENG_LIGHT_MUTEX_LOCK_SIZE = 0x0e2u, /* 226 bytes */
    ENG_LIGHT_MUTEX_UNLOCK_OFFSET = 0x207f070u,
    ENG_LIGHT_MUTEX_UNLOCK_SIZE = 0x07cu, /* 124 bytes */
    ENG_MUTEX_LOCK_PLT_OFFSET = 0x2bbfef8u,
    ENG_MUTEX_UNLOCK_PLT_OFFSET = 0x2bbff08u,
    ENG_STR_LMUTEX_FILE_OFFSET = 0x493bcaau,
    ENG_STR_LMUTEX_NOT_INIT_OFFSET = 0x493bd11u,
    ENG_STR_PMUTEX_FILE_OFFSET = 0x493c20eu,
    ENG_STR_PMUTEX_EDEADLK_OFFSET = 0x493c2bdu,
    ENG_STR_PMUTEX_EINVAL_OFFSET = 0x493c2f3u,
    ENG_STR_PMUTEX_EAGAIN_OFFSET = 0x493c319u,
    ENG_STR_PMUTEX_RUNTIME_OFFSET = 0x493c34du,

    ENG_MAT_HAS_X_OFFSET = 0x21c4200u,
    ENG_MAT_HAS_X_SIZE = 0x047u, /* 71 bytes */
    ENG_MAT_END_OFFSET = 0x21c41a0u,
    ENG_MAT_END_SIZE = 0x052u, /* 82 bytes */

    ENG_HEAP_OF_PTR_OFFSET = 0x207b720u,
    ENG_HEAP_OF_PTR_SIZE = 0x152u, /* 338 bytes */
    ENG_HEAP_GET_MGR_OFFSET = 0x207bbf0u,
    ENG_HEAP_MGR_PTR_OFFSET = 0x56a1c10u,
    ENG_HEAP_MGR_INIT_OFFSET = 0x56a1c0bu,
    ENG_HEAP_TLS_SLOT_OFFSET = 0x53e4568u,
    ENG_HEAP_RDLOCK_FN_OFFSET = 0x207f640u,
    ENG_HEAP_MISS_FN_OFFSET = 0x207fa50u,
    ENG_RWLOCK_UNLOCK_PLT_OFFSET = 0x2bc0ca8u,
    ENG_STR_RWLOCK_FILE_OFFSET = 0x493bd2bu,
    ENG_STR_RWLOCK_NOT_CREATED_OFFSET = 0x493be94u,
    ENG_STR_RWLOCK_INVALID_OFFSET = 0x493be69u,
    ENG_STR_RWLOCK_MAX_OFFSET = 0x493beebu,
    ENG_STR_RWLOCK_DEADLK_OFFSET = 0x493bf1au,

    ENG_RES_MAP_FIND_OFFSET = 0x26ae840u,
    ENG_RES_MAP_FIND_SIZE = 0x0c0u, /* 192 bytes */

    ENG_BIND_GFX_STAGE_OFFSET = 0x26d04e0u,
    ENG_BIND_GFX_STAGE_SIZE = 0x174u, /* 372 bytes */

    ENG_ZERO_CLEAR_OFFSET = 0x268f210u,
    ENG_ZERO_CLEAR_SIZE = 0x043u, /* 67 bytes */

    ENG_APPLY_CLEAR_COLORS_OFFSET = 0x26d1f80u,
    ENG_APPLY_CLEAR_COLORS_SIZE = 0x182u, /* 386 bytes */
    ENG_FMT_BYTES_OFFSET = 0x2164ed0u,
    ENG_FMT_BYTES_SIZE = 0x019u, /* 25 bytes */
    ENG_FMT_BYTES_TABLE_OFFSET = 0x47388d0u,
    ENG_GNM_SET_CLEAR_COLOR_OFFSET = 0x1073840u,

    ENG_LIST_FLAG_QUERY_OFFSET = 0x12ec5a0u,
    ENG_LIST_FLAG_QUERY_SIZE = 0x0bfu, /* 191 bytes */

    ENG_VEC88_FIND_OFFSET = 0x0f89b60u,
    ENG_VEC88_FIND_SIZE = 0x054u, /* 84 bytes */

    ENG_VSNPRINTF_WIDE_OFFSET = 0x20e77f0u,
    ENG_VSNPRINTF_WIDE_SIZE = 0x0fdu, /* 253 bytes */
    ENG_STR_WIDE_NULL_OFFSET = 0x47384b4u,

    ENG_MB_TO_WIDE_LEN_OFFSET = 0x20e2ff0u,
    ENG_MB_TO_WIDE_LEN_SIZE = 0x2f4u, /* 756 bytes */

    ENG_DRAW_MODEL_OFFSET = 0x21cfb30u,
    ENG_DRAW_MODEL_SIZE = 1640u,
    ENG_MAT_APPLY_OFFSET = 0x0e573d0u,
    ENG_MAT_APPLY_SIZE = 1567u,
    ENG_DRAW_MESH_OFFSET = 0x21d0640u,
    ENG_DRAW_MESH_SIZE = 2621u,

    ENG_MAT_LEAF_21C5860_OFFSET = 0x21c5860u,
    ENG_MAT_LEAF_21C5860_SIZE = 26u,
    ENG_MAT_LEAF_E4B0A0_OFFSET = 0x0e4b0a0u,
    ENG_MAT_LEAF_E4B0A0_SIZE = 19u,
    ENG_MAT_LEAF_21C4250_OFFSET = 0x21c4250u,
    ENG_MAT_LEAF_21C4250_SIZE = 7u,
    ENG_MAT_LEAF_229CAB0_OFFSET = 0x229cab0u,
    ENG_MAT_LEAF_229CAB0_SIZE = 75u,
    ENG_MAT_LEAF_EDF990_OFFSET = 0x0edf990u,
    ENG_MAT_LEAF_EDF990_SIZE = 16u,

    ENG_MAT_BIND_PROG_OFFSET = 0x292f510u,
    ENG_MAT_PARAM_BEGIN_OFFSET = 0x21c3f60u,
    ENG_MAT_PARAM_BY_NAME_OFFSET = 0x0edb160u,
    ENG_MAT_PARAM_INST_OFFSET = 0x0edca60u,
    ENG_MAT_TEX_BIND_OFFSET = 0x0e4b0c0u,
    ENG_MAT_TAIL_OFFSET = 0x0eddd20u,
    ENG_MAT_GLOBAL_BYTE_OFFSET = 0x5122740u,
    ENG_MAT_MGR_PTR_OFFSET = 0x5540dd8u,
    ENG_MAT_DS_GLOBAL_OFFSET = 0x55406c8u,
    ENG_DRAW_MODEL_BATCH_BYTE_OFFSET = 0x5540dd5u,
    ENG_DRAW_MESH_SKIN_C1_OFFSET = 0x21d1080u,
    ENG_DRAW_MESH_SKIN_C2_OFFSET = 0x21d1650u,
    ENG_DRAW_MESH_CULL_TBL_OFFSET = 0x4738fa0u,
    ENG_DRAW_INDEXED_OFFSET = 0x2169780u,
    ENG_DRAW_INDEXED_INST_OFFSET = 0x2169900u,

    /* Byte offsets inside BbCpu (bbcpu/src/cpu/cpu_internal.h). */
    BBCPU_OFF_V0_F0 = 0x90u,
    BBCPU_OFF_V1_F0 = 0xb0u,
    BBCPU_OFF_TCB = 0x2a8u,
};

static const uint64_t ENG_UPLOAD_CONST_FNV1A = 0x566503f1b3d864e9ull;
static const uint64_t ENG_YEBIS_WRAP_FNV1A = 0x4fd0e0884c224f3bull;
static const uint64_t ENG_YEBIS_FACTOR_FNV1A = 0xf8e1132638c32ff9ull;
static const uint64_t ENG_FRUSTUM_TEST_FNV1A = 0x6784e344d382069bull;
static const uint64_t ENG_MAT_APPLY_TEX_FNV1A = 0x5c515194c9dfa19eull;
static const uint64_t ENG_MAT_APPLY_TEX_ONE_FNV1A = 0xa7c758f1998663b9ull;
static const uint64_t ENG_UPDATE_CB_FNV1A = 0xb53c3896abfb40e9ull;
static const uint64_t ENG_OCC_UPDATE_FNV1A = 0xd19ac3f8e0c383a0ull;
static const uint64_t ENG_OCC_MARK_INVIS_FNV1A = 0xdeeb92c6b247f6e5ull;
static const uint64_t ENG_OCC_MARK_VIS_FNV1A = 0x6862ca69a695ff5aull;
static const uint64_t ENG_OCC_MARK_STATE6_FNV1A = 0x68335897dfedefd2ull;
static const uint64_t ENG_OCC_PUSH_BACK_FNV1A = 0xcff044f4c7ccb9aaull;
static const uint64_t ENG_GPARAM_BLEND_FNV1A = 0x5ff0f5482fab9fa3ull;
static const uint64_t ENG_GPARAM_ARRAY_HELPER_FNV1A = 0x5789a03738165002ull;
static const uint64_t ENG_LERP_F32_FNV1A = 0x0351dd0c0a715f4bull;
static const uint64_t ENG_LERP_F4_FNV1A = 0x3bbbc1875f9ee9e1ull;
static const uint64_t ENG_LERP_U32_FNV1A = 0x82c07b0fb04d682bull;
static const uint64_t ENG_LERP_U8_COPY_FNV1A = 0x8e5924357f8dbddeull;
static const uint64_t ENG_LERP_I32_FNV1A = 0x8cfe78be017cf1c1ull;
static const uint64_t ENG_LERP_U8_FNV1A = 0x000d6b03543e76a6ull;
static const uint64_t ENG_LERP_I16_FNV1A = 0xc5653c0a91ac7253ull;
static const uint64_t ENG_ALLOC_BUCKET_FNV1A = 0x51622928891dc63full;
static const uint64_t ENG_FRUSTUM_AABB_FNV1A = 0xe629d658f9d2d3a4ull;
static const uint64_t ENG_GPARAM_LOOKUP_FNV1A = 0x938690e783bc1243ull;
static const uint64_t ENG_CULL_SPHERE_FNV1A = 0x59cfdaa27d6d8226ull;
static const uint64_t ENG_CULL_BOX_FNV1A = 0x075bf972989e0e85ull;
static const uint64_t ENG_PARAM_LOOKUP_U32_FNV1A = 0xce7bb1df74495950ull;
static const uint64_t ENG_PARAM_GET_U32_FNV1A = 0x5ea800a675b21caeull;
static const uint64_t ENG_PARAM_LOOKUP_PTR3_FNV1A = 0x11d9838049c08911ull;
static const uint64_t ENG_PARAM_GET_PTR3_FNV1A = 0x9e37f8e911295690ull;
static const uint64_t ENG_FD4_RESREPO_FIND_FNV1A = 0x50411b6a13e1566full;
static const uint64_t ENG_FD4_RESNAME_EQUALS_FNV1A = 0x1e922d78b9c1df0aull;
static const uint64_t ENG_EVENT_FLAG_GET_FNV1A = 0xe630623fa919a0acull;
static const uint64_t ENG_HASHSET13_SCAN_FNV1A = 0xa34f43fd994f3849ull;
static const uint64_t ENG_SET_PIXEL_TEX_FNV1A = 0xa0147d11727a5a94ull;
static const uint64_t ENG_SET_DOMAIN_TEX_FNV1A = 0xf96200fa2345fda2ull;
static const uint64_t ENG_MAT_TEX_APPLY_OV_FNV1A = 0xb8c74aa5531a1b25ull;
static const uint64_t ENG_MAT_TEX_APPLY_FNV1A = 0x74ed050f7f39defcull;
static const uint64_t ENG_SCENE_NODE_COLLECT_FNV1A = 0x92b6e0b2c868a2ecull;
static const uint64_t ENG_WRAP_GETTER_A_FNV1A = 0x564517c84ebbfdaaull;
static const uint64_t ENG_WRAP_GETTER_B_FNV1A = 0x22d1da48f4ea4db7ull;
static const uint64_t ENG_SET_PIXEL_CB_FNV1A = 0x2fc36f204ae99e0bull;
static const uint64_t ENG_SET_DOMAIN_CB_FNV1A = 0x2a04bfca7212bbc6ull;
static const uint64_t ENG_SET_VERTEX_CB_FNV1A = 0x5afaf92d056374f8ull;
static const uint64_t ENG_AABB_OBB_INTERSECT_FNV1A = 0xa3dbec063c3a2f38ull;
static const uint64_t ENG_DLHEAP_ALLOC_FNV1A = 0x981c90cf7a1450aaull;
static const uint64_t ENG_DLHEAP_FREE_FNV1A = 0xe8855b536075e278ull;
static const uint64_t ENG_DLHEAP_ALLOC_ALIGNED_FNV1A = 0xf71f16ef77c98813ull;
static const uint64_t ENG_STD_SORT_PAIR16_FNV1A = 0x60e52fbeaf618c6dull;
static const uint64_t ENG_MUTEX_IS_INIT_FNV1A = 0x4621a0fcce3cb0fbull;
static const uint64_t ENG_RET0_LEAF_FNV1A = 0x437eaa18167ba675ull;
static const uint64_t ENG_NOP_LEAF_FNV1A = 0xaf647e4c8602ffd2ull;
static const uint64_t ENG_COMMIT_VB_FNV1A = 0x17cd3ad6657cf1afull;
static const uint64_t ENG_GNM_GET_BASE_FNV1A = 0x49d016865b353469ull;
static const uint64_t ENG_GNM_SET_BASE_FNV1A = 0x487487c01a299f3bull;
static const uint64_t ENG_GNM_SET_STRIDE_FNV1A = 0x285af4e99afeacddull;
static const uint64_t ENG_GNM_SET_NUM_ELEM_FNV1A = 0x16f990e4c0a50ff0ull;
static const uint64_t ENG_GNM_SET_MEM_TYPE_FNV1A = 0x1a7fa6c71b77c97bull;
static const uint64_t ENG_LIGHT_MUTEX_LOCK_FNV1A = 0x7ee8554087566209ull;
static const uint64_t ENG_LIGHT_MUTEX_UNLOCK_FNV1A = 0xc9815aad98c874a5ull;
static const uint64_t ENG_MAT_HAS_X_FNV1A = 0x5571b2de8c950a83ull;
static const uint64_t ENG_MAT_END_FNV1A = 0x0b7e3ee4041df68bull;
static const uint64_t ENG_HEAP_OF_PTR_FNV1A_RAW = 0x8b9c30f378de51b7ull;
static const uint64_t ENG_HEAP_OF_PTR_FNV1A_PATCHED = 0x500049db88228de2ull;
static const uint64_t ENG_HEAP_MGR_S1_FNV1A = 0x1b1c155be1f5ac28ull;
static const uint64_t ENG_HEAP_MGR_S2_FNV1A = 0xfb2b6d1725773da5ull;
static const uint64_t ENG_HEAP_MGR_S3_FNV1A = 0x02ec63c4ad8ea2bcull;
static const uint64_t ENG_RES_MAP_FIND_FNV1A = 0xc4ed9875d345d395ull;
static const uint64_t ENG_BIND_GFX_STAGE_FNV1A = 0x88ba51f3c9b3bcd5ull;
static const uint64_t ENG_ZERO_CLEAR_FNV1A = 0x6537b3f527e9b68aull;
static const uint64_t ENG_APPLY_CLEAR_COLORS_FNV1A = 0x1cc602670869b7cfull;
static const uint64_t ENG_FMT_BYTES_FNV1A = 0xf19ec05ae6fcd447ull;
static const uint64_t ENG_LIST_FLAG_QUERY_FNV1A = 0xd100ac7f02818c5full;
static const uint64_t ENG_VEC88_FIND_FNV1A = 0xb033975e67596151ull;
static const uint64_t ENG_VSNPRINTF_WIDE_FNV1A = 0x5c79159dcdae4faeull;
static const uint64_t ENG_MB_TO_WIDE_LEN_FNV1A = 0xb80676bd5b59a68aull;
static const uint64_t ENG_DRAW_MODEL_FNV1A = 0x4b656df8f3723c66ull;
static const uint64_t ENG_MAT_APPLY_FNV1A = 0x0783c65f614497faull;
static const uint64_t ENG_DRAW_MESH_FNV1A = 0x623edbcbc89afae1ull;
static const uint64_t ENG_MAT_LEAF_21C5860_FNV1A = 0xde221ad0be436797ull;
static const uint64_t ENG_MAT_LEAF_E4B0A0_FNV1A = 0xa1ef2574b7944eb2ull;
static const uint64_t ENG_MAT_LEAF_21C4250_FNV1A = 0x9a3c289819a5f736ull;
static const uint64_t ENG_MAT_LEAF_229CAB0_FNV1A = 0x39e40eee101d7836ull;
static const uint64_t ENG_MAT_LEAF_EDF990_FNV1A = 0x1cfe170f0ffb1f95ull;

typedef int32_t (ABI *EngSyncFn)(void *obj);

static uint64_t g_engine_image_base = 0;
static int g_has_upload_const = 0;
static int g_direct_upload_memcpy = 0;
static int g_has_alloc_bucket = 0;
static int g_has_yebis_factor = 0;
static int g_has_mutex_is_init = 0;
static int g_has_ret0_leaf = 0;
static int g_has_nop_leaf = 0;
static int g_has_heap_mgr_fast = 0;
static int g_has_fmt_bytes = 0;
static int g_has_set_pixel_cb = 0;
static int g_has_set_pixel_tex = 0;
static int g_has_set_domain_tex = 0;
static int g_has_set_domain_cb = 0;
static int g_has_update_cb = 0;
static int g_has_wrap_getter_a = 0;
static int g_has_wrap_getter_b = 0;
static int g_has_mat_has_x = 0;
static int g_has_draw_mesh = 0;
static int g_has_mat_leaf_21c5860 = 0;
static int g_has_mat_leaf_e4b0a0 = 0;
static int g_has_mat_leaf_21c4250 = 0;
static int g_has_mat_leaf_229cab0 = 0;
static int g_has_mat_leaf_edf990 = 0;
static EngSyncFn g_host_mutex_lock = NULL;
static EngSyncFn g_host_mutex_unlock = NULL;
static EngSyncFn g_host_rw_rdlock = NULL;
static EngSyncFn g_host_rw_unlock = NULL;
static uint32_t g_gparam_lerp_mask = 0;
static int g_engine_enabled = 0;

static _Atomic uint64_t g_upload_const_calls = 0;
static _Atomic uint64_t g_yebis_wrap_calls = 0;
static _Atomic uint64_t g_yebis_factor_calls = 0;
static _Atomic uint64_t g_frustum_test_calls = 0;
static _Atomic uint64_t g_mat_apply_tex_calls = 0;
static _Atomic uint64_t g_update_cb_calls = 0;
static _Atomic uint64_t g_occ_mark_invis_calls = 0;
static _Atomic uint64_t g_occ_update_calls = 0;
static _Atomic uint64_t g_gparam_blend_calls = 0;
static _Atomic uint64_t g_alloc_bucket_calls = 0;
static _Atomic uint64_t g_frustum_aabb_calls = 0;
static _Atomic uint64_t g_gparam_lookup_calls = 0;
static _Atomic uint64_t g_cull_sphere_calls = 0;
static _Atomic uint64_t g_cull_box_calls = 0;
static _Atomic uint64_t g_param_lookup_u32_calls = 0;
static _Atomic uint64_t g_param_lookup_ptr3_calls = 0;
static _Atomic uint64_t g_resrepo_find_calls = 0;
static _Atomic uint64_t g_resname_equals_calls = 0;
static _Atomic uint64_t g_event_flag_get_calls = 0;
static _Atomic uint64_t g_hashset13_scan_calls = 0;
static _Atomic uint64_t g_set_pixel_tex_calls = 0;
static _Atomic uint64_t g_set_domain_tex_calls = 0;
static _Atomic uint64_t g_mat_tex_override_calls = 0;
static _Atomic uint64_t g_mat_tex_bind_calls = 0;
static _Atomic uint64_t g_scene_node_collect_calls = 0;
static _Atomic uint64_t g_set_pixel_cb_calls = 0;
static _Atomic uint64_t g_set_domain_cb_calls = 0;
static _Atomic uint64_t g_set_vertex_cb_calls = 0;
static _Atomic uint64_t g_aabb_obb_calls = 0;
static _Atomic uint64_t g_dlheap_alloc_calls = 0;
static _Atomic uint64_t g_dlheap_free_calls = 0;
static _Atomic uint64_t g_dlheap_alloc_aligned_calls = 0;
static _Atomic uint64_t g_std_sort_pair16_calls = 0;
static _Atomic uint64_t g_mutex_is_init_calls = 0;
static _Atomic uint64_t g_ret0_leaf_calls = 0;
static _Atomic uint64_t g_nop_leaf_calls = 0;
static _Atomic uint64_t g_commit_vb_calls = 0;
static _Atomic uint64_t g_lmutex_lock_calls = 0;
static _Atomic uint64_t g_lmutex_unlock_calls = 0;
static _Atomic uint64_t g_mat_has_x_calls = 0;
static _Atomic uint64_t g_mat_end_calls = 0;
static _Atomic uint64_t g_heap_of_ptr_calls = 0;
static _Atomic uint64_t g_res_map_find_calls = 0;
static _Atomic uint64_t g_bind_gfx_stage_calls = 0;
static _Atomic uint64_t g_zero_clear_calls = 0;
static _Atomic uint64_t g_apply_clear_colors_calls = 0;
static _Atomic uint64_t g_list_flag_query_calls = 0;
static _Atomic uint64_t g_vec88_find_calls = 0;
static _Atomic uint64_t g_vsnprintf_wide_calls = 0;
static _Atomic uint64_t g_mb_to_wide_len_calls = 0;
static _Atomic uint64_t g_draw_model_calls = 0;
static _Atomic uint64_t g_mat_apply_calls = 0;
static _Atomic uint64_t g_draw_mesh_calls = 0;

static uint64_t engine_fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

static inline uint64_t engine_pop_ret_rc(BbGuestRegs *regs) {
    uint64_t ret = 0;
    memcpy(&ret, (const void *)(uintptr_t)regs->r[4], sizeof(ret));
    regs->r[4] += 8;
    return ret;
}

static inline uint16_t engine_load_u16(const uint8_t *p) {
    uint16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t engine_load_u32(const uint8_t *p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int32_t engine_load_i32(const uint8_t *p) {
    int32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t engine_load_u64(const uint8_t *p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float engine_load_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void engine_store_u16(uint8_t *p, uint16_t v) { memcpy(p, &v, sizeof(v)); }
static inline void engine_store_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void engine_store_i32(uint8_t *p, int32_t v) { memcpy(p, &v, sizeof(v)); }
static inline void engine_store_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, sizeof(v)); }
static inline void engine_store_f32(uint8_t *p, float v) { memcpy(p, &v, sizeof(v)); }

static inline int16_t engine_load_i16(const uint8_t *p) {
    int16_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint32_t eng_lzcnt32(uint32_t x) {
    return x ? (uint32_t)__builtin_clz(x) : 32u;
}

static inline uint32_t eng_tzcnt32(uint32_t x) {
    return x ? (uint32_t)__builtin_ctz(x) : 32u;
}

static inline uint64_t eng_call_abi1(BbCpu *cpu, uintptr_t fn, uint64_t a) {
    return bbcpu_call_abi_cpu(cpu, fn, 1, &a);
}

static inline uint64_t eng_call_abi2(BbCpu *cpu, uintptr_t fn, uint64_t a, uint64_t b) {
    const uint64_t args[2] = {a, b};
    return bbcpu_call_abi_cpu(cpu, fn, 2, args);
}

static inline uint64_t eng_call_abi3(BbCpu *cpu, uintptr_t fn, uint64_t a, uint64_t b, uint64_t c) {
    const uint64_t args[3] = {a, b, c};
    return bbcpu_call_abi_cpu(cpu, fn, 3, args);
}

static inline uint64_t eng_call_abi4(BbCpu *cpu, uintptr_t fn, uint64_t a, uint64_t b, uint64_t c,
                                     uint64_t d) {
    const uint64_t args[4] = {a, b, c, d};
    return bbcpu_call_abi_cpu(cpu, fn, 4, args);
}

static inline uint64_t eng_call_abi5(BbCpu *cpu, uintptr_t fn, uint64_t a, uint64_t b, uint64_t c,
                                     uint64_t d, uint64_t e) {
    const uint64_t args[5] = {a, b, c, d, e};
    return bbcpu_call_abi_cpu(cpu, fn, 5, args);
}

static inline uint64_t eng_call_abi6(BbCpu *cpu, uintptr_t fn, uint64_t a, uint64_t b, uint64_t c,
                                     uint64_t d, uint64_t e, uint64_t f) {
    const uint64_t args[6] = {a, b, c, d, e, f};
    return bbcpu_call_abi_cpu(cpu, fn, 6, args);
}

static inline uint64_t dinkum_hash_u64(uint64_t key) {
    const int64_t x = (int64_t)((key & 0x7fffffffffffffffull) ^ 0xdeadbeefull);
    const int64_t q = x / 127773;
    const int64_t r = x % 127773;
    int64_t h = (r * 0x41a7) + (q * -0xb14);
    if (h < 0) h += 0x7fffffffffffffffLL;
    return (uint64_t)h;
}

static inline uint64_t dinkum_bucket_first(const uint8_t *map, uint64_t hash,
                                           uint64_t *out_stop) {
    const uint64_t end_node = engine_load_u64(map + 0x08u);
    const uint64_t vec = engine_load_u64(map + 0x28u);
    const uint64_t mask = engine_load_u64(map + 0x48u);
    const uint64_t max_idx = engine_load_u64(map + 0x50u);
    uint64_t b = hash & mask;
    if (max_idx <= b) b += ~(mask >> 1);
    const uint64_t off = b * 0x30u;
    const uint64_t first = engine_load_u64((const uint8_t *)(uintptr_t)(vec + off + 0x10u));
    if (first == end_node) {
        *out_stop = end_node;
        return end_node;
    }
    const uint64_t last = engine_load_u64((const uint8_t *)(uintptr_t)(vec + off + 0x28u));
    *out_stop = engine_load_u64((const uint8_t *)(uintptr_t)last);
    return first;
}

static inline uint64_t dinkum_find_u32(const uint8_t *map, uint32_t key) {
    const uint64_t end_node = engine_load_u64(map + 0x08u);
    uint64_t stop = end_node;
    uint64_t node = dinkum_bucket_first(map, dinkum_hash_u64((uint64_t)key), &stop);
    while (node != stop) {
        const uint32_t nk = engine_load_u32((const uint8_t *)(uintptr_t)(node + 0x10u));
        if (nk >= key) return (key >= nk) ? node : end_node;
        node = engine_load_u64((const uint8_t *)(uintptr_t)node);
    }
    return end_node;
}

static inline uint64_t dinkum_find_u64_masked_hash(const uint8_t *map, uint64_t key) {
    const uint64_t end_node = engine_load_u64(map + 0x08u);
    uint64_t stop = end_node;
    uint64_t node = dinkum_bucket_first(map, dinkum_hash_u64(key), &stop);
    while (node != stop) {
        const uint64_t nk = engine_load_u64((const uint8_t *)(uintptr_t)(node + 0x10u));
        if (nk >= key) return (key >= nk) ? node : end_node;
        node = engine_load_u64((const uint8_t *)(uintptr_t)node);
    }
    return end_node;
}

static inline int32_t x86_cvttss2si32(float v) {
    if (!(v >= -2147483648.0f && v < 2147483648.0f)) return (int32_t)0x80000000u;
    return (int32_t)v;
}

static inline uint32_t x86_cvttss2si64_lo32(float v) {
    if (!(v >= -9223372036854775808.0f && v < 9223372036854775808.0f)) return 0u;
    return (uint32_t)(int64_t)v;
}

static inline uint32_t engine_f32_bits(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, sizeof(b));
    return b;
}

#if defined(__ARM_NEON)
static inline float32x4_t engine_load_f32x4(const uint8_t *p) {
    float tmp[4];
    memcpy(tmp, p, sizeof(tmp));
    return vld1q_f32(tmp);
}
static inline uint32x4_t engine_load_u32x4(const uint8_t *p) {
    uint32_t tmp[4];
    memcpy(tmp, p, sizeof(tmp));
    return vld1q_u32(tmp);
}
static inline void engine_store_f32x4(uint8_t *p, float32x4_t v) {
    float tmp[4];
    vst1q_f32(tmp, v);
    memcpy(p, tmp, sizeof(tmp));
}
#endif

static inline float engine_rc_get_xmm_f32(const BbCpu *cpu, size_t off) {
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)cpu + off, sizeof(v));
    return v;
}

static inline void engine_rc_set_xmm0_f32(BbCpu *cpu, float v) {
    uint8_t *p = (uint8_t *)cpu + BBCPU_OFF_V0_F0;
    memset(p, 0, 16);
    memcpy(p, &v, sizeof(v));
}

/* IEEE-754 sign-bit flip matching x86 `vxorps reg, [0x80000000]`. */
static inline float engine_neg_f32(float v) {
    uint32_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    bits ^= 0x80000000u;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline void engine_yebis_assert(uint32_t msg_off, uint32_t func_off) {
    const uint64_t base = g_engine_image_base;
    bb_guest_call_abi2((const void *)(uintptr_t)(base + ENG_YEBIS_ASSERT_PLT_OFFSET),
                   base + msg_off, base + func_off);
}

/* Exact equivalent of 0x26addc0 (CG::ResourceBinder::allocBucket). */
static uint64_t alloc_bucket_core(BbCpu *cpu, uint8_t *pool, uint64_t *handle, uint64_t size) {
    if (size > 0x10000ull) return 0u;
    const uint64_t base = g_engine_image_base;
    const uint32_t shift = (32u - eng_lzcnt32((uint32_t)size - 1u)) & 31u;
    const uint32_t mask = 0xffffffffu << shift;
    const uint32_t avail_in = engine_load_u32(pool + 0x90u);
    const uint32_t idx = eng_tzcnt32(avail_in & mask);

    if (idx >= 16u) {
        const uint64_t alloc = engine_load_u64(pool + 0x00u);
        uint64_t chunk = eng_call_abi2(cpu, base + ENG_ALLOC_REFILL_OFFSET, alloc, 0x10000ull);
        if (chunk == 0u) {
            eng_call_abi2(cpu, base + ENG_ALLOC_FLUSH_OFFSET, alloc, (uint64_t)(uintptr_t)handle);
            chunk = eng_call_abi2(cpu, base + ENG_ALLOC_REFILL_OFFSET, alloc, 0x10000ull);
            if (chunk == 0u) return 0u;
        }
        uint8_t *cp = (uint8_t *)(uintptr_t)chunk;
        const uint64_t ret = engine_load_u64(cp + 0x08u);
        if ((uint32_t)size == 0x10000u) {
            engine_store_u64(cp + 0x28u, engine_load_u64(pool + 0x88u));
            engine_store_u64(pool + 0x88u, chunk);
        } else {
            const uint32_t rem = 0x10000u - (uint32_t)size;
            const uint32_t new_bin = 31u - eng_lzcnt32(rem);
            engine_store_u64(cp + 0x00u, (uint64_t)(uint32_t)size);
            engine_store_u64(cp + 0x28u, engine_load_u64(pool + 0x08u + (size_t)new_bin * 8u));
            engine_store_u64(pool + 0x08u + (size_t)new_bin * 8u, chunk);
            engine_store_u32(pool + 0x90u, engine_load_u32(pool + 0x90u) | (1u << new_bin));
        }
        return ret;
    }

    uint8_t *cp = (uint8_t *)(uintptr_t)engine_load_u64(pool + 0x08u + (size_t)idx * 8u);
    const uint64_t used64 = engine_load_u64(cp + 0x00u);
    const uint32_t used = (uint32_t)used64;
    const uint64_t ret = engine_load_u64(cp + 0x08u) + (uint64_t)used;
    const uint32_t new_used = used + (uint32_t)size;
    engine_store_u64(cp + 0x00u, (uint64_t)new_used);

    if (new_used == 0x10000u) {
        const uint64_t next = engine_load_u64(cp + 0x28u);
        engine_store_u64(pool + 0x08u + (size_t)idx * 8u, next);
        if (next == 0u) engine_store_u32(pool + 0x90u, avail_in & ~(1u << idx));
        engine_store_u64(cp + 0x28u, engine_load_u64(pool + 0x88u));
        engine_store_u64(pool + 0x88u, (uint64_t)(uintptr_t)cp);
    } else {
        const uint32_t rem = 0x10000u - new_used;
        const uint32_t new_bin = 31u - eng_lzcnt32(rem);
        if (new_bin != idx) {
            const uint64_t next = engine_load_u64(cp + 0x28u);
            engine_store_u64(pool + 0x08u + (size_t)idx * 8u, next);
            engine_store_u64(cp + 0x28u, engine_load_u64(pool + 0x08u + (size_t)new_bin * 8u));
            engine_store_u64(pool + 0x08u + (size_t)new_bin * 8u, (uint64_t)(uintptr_t)cp);
            uint32_t avail = avail_in;
            if (next == 0u) avail &= ~(1u << idx);
            avail |= (1u << new_bin);
            engine_store_u32(pool + 0x90u, avail);
        }
    }
    return ret;
}

/* Exact equivalent of 0x26adb90 (CG::ResourceBinder::uploadConstants):
 *   rdi = entry, rsi = ctx, rdx = stage_tbl, rcx = bind, r8 = src */
static void upload_constants_core(BbCpu *cpu, uint8_t *entry, uint8_t *ctx,
                                  const uint8_t *stage_tbl, uint8_t *bind, const void *src) {
    const uint64_t base = g_engine_image_base;
    uint64_t handle = (uint64_t)(uintptr_t)(ctx + 0x10);
    const uint64_t size = (uint64_t)engine_load_u32(bind + 0x2c);

    const uint64_t dst = g_has_alloc_bucket
        ? alloc_bucket_core(cpu, ctx + 0xb3e0, &handle, size)
        : eng_call_abi3(cpu, base + ENG_UPLOAD_ALLOC_BUCKET_OFFSET,
                        (uint64_t)(uintptr_t)(ctx + 0xb3e0),
                        (uint64_t)(uintptr_t)&handle,
                        size);
    if (!dst) return;

    const uint64_t key = (uint64_t)(uintptr_t)(bind + 0x18);
    if (g_direct_upload_memcpy) {
        runtime_guest_memcpy((void *)(uintptr_t)dst, src, (size_t)size);
    } else {
        eng_call_abi3(cpu, base + ENG_UPLOAD_MEMCPY_PLT_OFFSET,
                      dst, (uint64_t)(uintptr_t)src, size);
    }

    uint8_t *slot = NULL;
    const uint16_t eidx = engine_load_u16(entry + 0x18);
    const uint64_t buckets_addr = engine_load_u64(entry + 0x08);
    const uint8_t *buckets = (const uint8_t *)(uintptr_t)buckets_addr;

    if (buckets != NULL) {
        if (eidx > 0xfu) {
            const uint32_t count = engine_load_u32(entry + 0x10);
            const uint32_t tail_limit = count ? (((count + 0x7fu) & 0x7fu) + 1u) : 0u;
            for (const uint8_t *bp = buckets;; bp += 8) {
                const uint64_t baddr = engine_load_u64(bp);
                if (!baddr) break;
                const uint32_t limit = engine_load_u64(bp + 8) ? 128u : tail_limit;
                uint8_t *cand = (uint8_t *)(uintptr_t)baddr;
                for (uint32_t i = 0; i < limit; ++i, cand += 16) {
                    if (engine_load_u64(cand) == key) {
                        slot = cand;
                        goto found_slot;
                    }
                }
            }
        } else {
            const uint8_t *cache = (const uint8_t *)(uintptr_t)engine_load_u64(bind + 0x50);
            const uint32_t cached = engine_load_u16(cache + (size_t)eidx * 2u);
            if (cached != 0u) {
                const uint32_t pos = cached - 1u;
                if (pos < engine_load_u32(entry + 0x10)) {
                    const uint64_t baddr = engine_load_u64(buckets + (size_t)(pos >> 7) * 8u);
                    const uint64_t caddr = baddr + ((size_t)(pos & 0x7fu) << 4);
                    if (caddr != 0u) {
                        slot = (uint8_t *)(uintptr_t)caddr;
                        if (engine_load_u64(slot) == key) {
                            goto found_slot;
                        }
                        slot = NULL;
                    }
                }
            }
        }
    }

    if (engine_load_u32(entry + 0x10) == 0xffffu) {
        eng_call_abi2(cpu, base + ENG_UPLOAD_GROW_OFFSET,
                      (uint64_t)(uintptr_t)entry,
                      (uint64_t)(uintptr_t)ctx);
    }

    const uint64_t new_slot = eng_call_abi1(cpu, base + ENG_UPLOAD_ALLOC_SLOT_OFFSET,
                                            (uint64_t)(uintptr_t)entry);
    if (!new_slot) return;

    slot = (uint8_t *)(uintptr_t)new_slot;
    engine_store_u64(slot, key);
    const uint16_t eidx_post = engine_load_u16(entry + 0x18);
    if (eidx_post <= 0xfu) {
        uint8_t *cache = (uint8_t *)(uintptr_t)engine_load_u64(bind + 0x50);
        engine_store_u16(cache + (size_t)eidx_post * 2u, engine_load_u16(entry + 0x10));
    }

found_slot:
    engine_store_u64(slot + 0x08, dst);

    const uint32_t mask = engine_load_u32(bind + 0x44);
    uint32_t hi = mask >> 16;
    const uint32_t lo = mask & 0xffffu;
    while (hi) {
        const uint32_t s = (uint32_t)__builtin_ctz(hi);
        hi &= ~(1u << s);
        uint8_t *dirty = ctx + (size_t)s * 0x640u + 0x78u;
        const uint8_t *stage = stage_tbl + (size_t)s * 0x4f8u + 0xa18u;
        uint64_t bits = lo;
        do {
            const uint32_t b = bits ? (uint32_t)__builtin_ctzll(bits) : 64u;
            if (engine_load_u64(stage + (size_t)b * 8u) == (uint64_t)(uintptr_t)bind) {
                const uint64_t prev = engine_load_u64(dirty);
                engine_store_u64(dirty, prev | (1ull << ((b + 16u) & 63u)));
            }
            bits -= 1ull << (b & 63u);
        } while (bits);
    }
}

/* Exact equivalent of 0xbdbe90 (Yebis GPUPostEffect::GetDepthConversionFactor). */
static int32_t yebis_factor_core(uint8_t *self, float *out_factor,
                                 int32_t src_fmt, int32_t dst_fmt,
                                 float store_scale, float store_offset) {
    const uint64_t dirty_fn = g_engine_image_base + ENG_YEBIS_UPDATE_DIRTY_OFFSET;

    if (src_fmt == 6) src_fmt = engine_load_i32(self + 0x454);
    if (dst_fmt == 6) dst_fmt = engine_load_i32(self + 0x454);

    if (out_factor == NULL) {
        engine_yebis_assert(ENG_STR_ASSERT_OUT_NULL_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if (src_fmt == 7) {
        engine_yebis_assert(ENG_STR_ASSERT_SRC_VIEW_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if (dst_fmt == 7) {
        engine_yebis_assert(ENG_STR_ASSERT_DST_VIEW_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if ((uint32_t)src_fmt >= 4u) {
        engine_yebis_assert(ENG_STR_ASSERT_SRC_RANGE_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }
    if ((uint32_t)dst_fmt >= 4u) {
        engine_yebis_assert(ENG_STR_ASSERT_DST_RANGE_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }

    if (self[0x6d5] != 0u) {
        bb_guest_call_abi1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
    }

    float scale = 1.0f;
    float offset = 0.0f;

    if (src_fmt != dst_fmt) {
        const int32_t lo = (src_fmt <= dst_fmt) ? src_fmt : dst_fmt;
        const int32_t hi = (src_fmt >= dst_fmt) ? src_fmt : dst_fmt;
        int inv = 0;
        if (lo == dst_fmt) {
            if (hi != src_fmt) {
                engine_yebis_assert(ENG_STR_ASSERT_INV_SRC_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
            }
            inv = 1;
            if (hi == dst_fmt) {
                engine_yebis_assert(ENG_STR_ASSERT_INV_DST_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
            }
        }

        const float znear = engine_load_f32(self + 0x57c);
        const float zfar = engine_load_f32(self + 0x580);
        if (self[0x6d5] != 0u) {
            bb_guest_call_abi1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
        }

        if (lo <= 0 && hi > 0) {
            const float c60 = engine_load_f32(self + 0xc60);
            scale = ((zfar - znear) * c60) / (znear * zfar);
            const float base_off = 1.0f - (c60 / znear);
            offset = (scale * 0.0f) + base_off;
        }
        if (lo <= 1 && hi >= 2) {
            const float c50 = engine_load_f32(self + 0xc50);
            scale = scale * c50;
            offset = (offset * c50) + engine_load_f32(self + 0xc54);
        }
        if (lo <= 2 && hi >= 3) {
            const float c58 = engine_load_f32(self + 0xc58);
            const float tmp = (offset * c58) + engine_load_f32(self + 0xc5c);
            if (self[0x6d5] != 0u) {
                bb_guest_call_abi1((const void *)(uintptr_t)dirty_fn, (uint64_t)(uintptr_t)self);
            }
            const float s_mul = scale * c58;
            float dscale = 0.0f;
            if (self[0xc4c] != 0u) {
                const uint8_t *dof = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x128);
                dscale = engine_load_f32(dof + 0x1b0);
            }
            scale = s_mul * dscale;
            offset = (tmp * dscale) + 0.0f;
        }
        if (inv) {
            offset = engine_neg_f32(offset) / scale;
            scale = 1.0f / scale;
        }
    }

    if (store_scale == 0.0f) {
        engine_yebis_assert(ENG_STR_ASSERT_SCALE_ZERO_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
    }

    if (!(store_scale == 1.0f && store_offset == 0.0f)) {
        const float s_inv = 1.0f / store_scale;
        const float o_div = store_offset / store_scale;
        offset = offset - (scale * o_div);
        scale = scale * s_inv;
    }

    out_factor[0] = scale;
    out_factor[1] = offset;
    out_factor[2] = 1.0f / scale;
    out_factor[3] = engine_neg_f32(offset) / scale;

    if (self[0xc4b] != 0u && self[0xc4c] != 0u) {
        if (!(engine_load_f32(self + 0xc60) == engine_load_f32(self + 0x6d8))) {
            engine_yebis_assert(ENG_STR_ASSERT_BASE_DIST_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
        }
        const uint8_t *dof = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x128);
        if (!(engine_load_f32(self + 0xc50) == engine_load_f32(dof + 0x1b4) &&
              engine_load_f32(self + 0xc54) == engine_load_f32(dof + 0x1b8) &&
              engine_load_f32(self + 0xc58) == engine_load_f32(dof + 0x1bc) &&
              engine_load_f32(self + 0xc5c) == engine_load_f32(dof + 0x1c0))) {
            engine_yebis_assert(ENG_STR_ASSERT_SCALE_OFF_OFFSET, ENG_STR_GET_FACTOR_FUNC_OFFSET);
        }
    }

    return 0;
}

/* Exact equivalent of 0xbb2dc0 (Yebis depth value conversion wrapper). */
static float yebis_wrap_core(int32_t src_fmt, int32_t dst_fmt, float val) {
    const uint64_t global_slot = g_engine_image_base + ENG_YEBIS_GLOBAL_PTR_OFFSET;
    uint8_t *self = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)global_slot);

    if (src_fmt == 7) {
        const float znear = engine_load_f32(self + 0x57c);
        const float zfar = engine_load_f32(self + 0x580);
        const float num = zfar * (val - znear);
        const float den = zfar - znear;
        val = (num / den) / val;
        src_fmt = 0;
    }

    const int32_t dst_adj = (dst_fmt == 7) ? 0 : dst_fmt;
    float d_factor[2] = {1.0f, 0.0f};
    float s_factor[2] = {1.0f, 0.0f};

    if (engine_load_u64(self + 0x448) != 0u || engine_load_u64(self + 0x50) != 0u) {
        uint8_t *next = self;
        if (engine_load_i32(self + 0x450) == 8) {
            engine_yebis_assert(ENG_STR_IS_DEPTH_SRC_OFFSET, ENG_STR_IS_DEPTH_FUNC_OFFSET);
            next = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)global_slot);
        }
        d_factor[0] = engine_load_f32(self + 0x458);
        d_factor[1] = engine_load_f32(self + 0x45c);
        s_factor[0] = engine_load_f32(self + 0x460);
        s_factor[1] = engine_load_f32(self + 0x464);
        self = next;
    }

    float conv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t rc = 0;
    if (g_has_yebis_factor) {
        rc = yebis_factor_core(self, conv, src_fmt, dst_adj, 1.0f, 0.0f);
    } else {
        const uint64_t gpr[6] = {
            (uint64_t)(uintptr_t)self,
            (uint64_t)(uintptr_t)conv,
            (uint64_t)(uint32_t)src_fmt,
            (uint64_t)(uint32_t)dst_adj,
            0u, 0u
        };
        uint8_t xmm[8][16];
        memset(xmm, 0, sizeof(xmm));
        const float one = 1.0f;
        memcpy(xmm[0], &one, sizeof(one));
        uint64_t out_gpr[2] = {0u, 0u};
        uint8_t out_xmm[2][16];
        memset(out_xmm, 0, sizeof(out_xmm));
        bbcpu_call_full(g_engine_image_base + ENG_YEBIS_FACTOR_OFFSET, gpr, xmm, out_gpr, out_xmm);
        rc = (int32_t)out_gpr[0];
    }

    if (rc >= 0) {
        if (src_fmt == 6 && !(s_factor[0] == 1.0f && s_factor[1] == 0.0f)) {
            conv[1] = (s_factor[1] * conv[0]) + conv[1];
            conv[0] = s_factor[0] * conv[0];
        }
        if (dst_adj == 6 && !(d_factor[0] == 1.0f && d_factor[1] == 0.0f)) {
            const float c0 = d_factor[0] * conv[0];
            const float c1 = d_factor[1] + (d_factor[0] * conv[1]);
            conv[0] = c0;
            conv[1] = c1;
        }
    }

    float res = conv[1] + (val * conv[0]);
    if (dst_fmt == 7) {
        const uint8_t *cur = (const uint8_t *)(uintptr_t)engine_load_u64(
            (const uint8_t *)(uintptr_t)global_slot);
        const float znear = engine_load_f32(cur + 0x57c);
        const float zfar = engine_load_f32(cur + 0x580);
        res = engine_neg_f32(znear * zfar) / ((res * (zfar - znear)) - zfar);
    }
    return res;
}

static ABI void native_upload_constants(void *entry, void *ctx, const void *stage_tbl,
                                        void *bind, const void *src) {
    atomic_fetch_add_explicit(&g_upload_const_calls, 1u, memory_order_relaxed);
    upload_constants_core(NULL, (uint8_t *)entry, (uint8_t *)ctx, (const uint8_t *)stage_tbl,
                          (uint8_t *)bind, src);
}

static void native_upload_constants_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_upload_const_calls, 1u, memory_order_relaxed);
    upload_constants_core(cpu,
                          (uint8_t *)(uintptr_t)regs->r[7],
                          (uint8_t *)(uintptr_t)regs->r[6],
                          (const uint8_t *)(uintptr_t)regs->r[2],
                          (uint8_t *)(uintptr_t)regs->r[1],
                          (const void *)(uintptr_t)regs->r[8]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI float native_yebis_wrap(void *unused, int32_t src_fmt, int32_t dst_fmt, float val) {
    (void)unused;
    atomic_fetch_add_explicit(&g_yebis_wrap_calls, 1u, memory_order_relaxed);
    return yebis_wrap_core(src_fmt, dst_fmt, val);
}

static void native_yebis_wrap_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_yebis_wrap_calls, 1u, memory_order_relaxed);
    const float val = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V0_F0);
    const float res = yebis_wrap_core((int32_t)regs->r[6], (int32_t)regs->r[2], val);
    engine_rc_set_xmm0_f32(cpu, res);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI int32_t native_yebis_factor(void *self, float *out_factor,
                                       int32_t src_fmt, int32_t dst_fmt,
                                       float store_scale, float store_offset) {
    atomic_fetch_add_explicit(&g_yebis_factor_calls, 1u, memory_order_relaxed);
    return yebis_factor_core((uint8_t *)self, out_factor, src_fmt, dst_fmt,
                             store_scale, store_offset);
}

static void native_yebis_factor_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_yebis_factor_calls, 1u, memory_order_relaxed);
    const float store_scale = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V0_F0);
    const float store_offset = engine_rc_get_xmm_f32(cpu, BBCPU_OFF_V1_F0);
    regs->r[0] = (uint64_t)(int64_t)yebis_factor_core(
        (uint8_t *)(uintptr_t)regs->r[7],
        (float *)(uintptr_t)regs->r[6],
        (int32_t)regs->r[2],
        (int32_t)regs->r[1],
        store_scale,
        store_offset);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x0e4a6b0 (Frustum::testPlane).
 * Matches `vandps (xyz mask)`, `vaddps (0,0,0,1)`, tree-reduced dot product,
 * double `vhaddps`, and ordered strict `dot > 0.0f` (`vucomiss` + `seta`). */
static uint32_t frustum_test_plane_core(const uint8_t *frustum, const uint8_t *mask_ptr) {
    if (!frustum || !mask_ptr) return 0u;
    const uint32_t count = engine_load_u32(frustum + 0x08u);
    if (count == 0u) return 0u;
    const uint8_t *entries = (const uint8_t *)(uintptr_t)engine_load_u64(frustum + 0x00u);
    if (!entries) return 0u;

    uint32_t inside = 0u;
#if defined(__ARM_NEON)
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const float32x4_t w_one = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t c0 = engine_load_f32x4(frustum + 0x10u);
    const float32x4_t c1 = engine_load_f32x4(frustum + 0x20u);
    const float32x4_t c2 = engine_load_f32x4(frustum + 0x30u);
    const float32x4_t c3 = engine_load_f32x4(frustum + 0x40u);
    const float32x4_t mask = engine_load_f32x4(mask_ptr);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32x4_t raw = engine_load_u32x4(entries + (size_t)i * 16u);
        const float32x4_t p = vaddq_f32(w_one, vreinterpretq_f32_u32(vandq_u32(xyz_mask, raw)));
        const float32x4_t t0 = vaddq_f32(vmulq_f32(c0, vdupq_laneq_f32(p, 0)),
                                         vmulq_f32(c1, vdupq_laneq_f32(p, 1)));
        const float32x4_t t1 = vaddq_f32(vmulq_f32(c2, vdupq_laneq_f32(p, 2)),
                                         vmulq_f32(c3, vdupq_laneq_f32(p, 3)));
        const float32x4_t prod = vmulq_f32(mask, vaddq_f32(t0, t1));
        float f[4];
        vst1q_f32(f, prod);
        const float dot = (f[0] + f[1]) + (f[2] + f[3]);
        if (dot > 0.0f) ++inside;
    }
#else
    float c0[4], c1[4], c2[4], c3[4], mask[4];
    memcpy(c0, frustum + 0x10u, 16u);
    memcpy(c1, frustum + 0x20u, 16u);
    memcpy(c2, frustum + 0x30u, 16u);
    memcpy(c3, frustum + 0x40u, 16u);
    memcpy(mask, mask_ptr, 16u);
    for (uint32_t i = 0u; i < count; ++i) {
        float e[4];
        memcpy(e, entries + (size_t)i * 16u, 16u);
        const float p0 = 0.0f + e[0];
        const float p1 = 0.0f + e[1];
        const float p2 = 0.0f + e[2];
        const float p3 = 1.0f;
        float f[4];
        for (int k = 0; k < 4; ++k) {
            const float t0 = (c0[k] * p0) + (c1[k] * p1);
            const float t1 = (c2[k] * p2) + (c3[k] * p3);
            f[k] = mask[k] * (t0 + t1);
        }
        const float dot = (f[0] + f[1]) + (f[2] + f[3]);
        if (dot > 0.0f) ++inside;
    }
#endif
    if (count == inside) return 0u;
    return (inside == 0u) ? 2u : 1u;
}

/* Exact equivalent of 0x0eddff0 (FD4::MaterialParameters::applyTextures)
 * with 0x0edfb60 inlined directly. */
static void mat_apply_textures_core(uint8_t *mat, uint8_t *target) {
    if (!mat || !target) return;
    uint32_t mask = engine_load_u32(mat + 0x104u);
    if (mask == 0u) return;

    uint8_t *slot = mat + 0x108u;
    const float cur_time = engine_load_f32(target + 0x48u);
    const float rate = engine_load_f32(target + 0xf0u);
    for (uint32_t idx = 0u; idx <= 15u && mask != 0u; ++idx, slot += 0x14u, mask >>= 1u) {
        if ((mask & 1u) == 0u) continue;
        const int32_t tex_slot = engine_load_i32(slot + 0x00u);
        if (tex_slot < 0) continue;
        const float prev_time = engine_load_f32(slot + 0x10u);
        const float acc = engine_load_f32(slot + 0x0cu);
        const float next = ((cur_time - prev_time) * rate) + acc;
        engine_store_f32(slot + 0x0cu, next);
        engine_store_f32(slot + 0x10u, cur_time);
        if ((uint32_t)tex_slot > 0x13u) continue;
        const float v0 = next * engine_load_f32(slot + 0x04u);
        const float v1 = next * engine_load_f32(slot + 0x08u);
        const uint64_t packed = (uint64_t)engine_f32_bits(v0) |
                                ((uint64_t)engine_f32_bits(v1) << 32);
        const uint32_t prev_bits = engine_load_u32(target + 0x4cu);
        engine_store_u32(target + 0x4cu, prev_bits | (1u << (uint32_t)tex_slot));
        engine_store_u64(target + 0x50u + (size_t)(uint32_t)tex_slot * 8u, packed);
    }
}

/* Exact equivalent of 0x2168a20 (CG::GraphicsContext::updateConstantBuffer).
 * Calls upload_constants_core directly when bind[0x3b] & 4 (and 0x26adb90 verified). */
static void update_const_buf_core(BbCpu *cpu, uint8_t *ctx, const uint8_t *stage_tbl,
                                  uint8_t *bind, uint32_t a3, uint64_t a4, const void *src,
                                  uint32_t a6, uint32_t a7, uint64_t rc_rsp) {
    if (!ctx || !bind) return;
    const uint64_t base = g_engine_image_base;
    const uint64_t gnm_ctx = (uint64_t)(uintptr_t)(ctx + 0x10u);
    const uint8_t flags = bind[0x3bu];

    if (flags & 0x04u) {
        if (g_has_upload_const) {
            upload_constants_core(cpu, ctx + 0xb3c0u, ctx, stage_tbl, bind, src);
        } else {
            eng_call_abi5(cpu, base + ENG_UPLOAD_CONST_OFFSET,
                          (uint64_t)(uintptr_t)(ctx + 0xb3c0u),
                          (uint64_t)(uintptr_t)ctx,
                          (uint64_t)(uintptr_t)stage_tbl,
                          (uint64_t)(uintptr_t)bind,
                          (uint64_t)(uintptr_t)src);
        }
        eng_call_abi1(cpu, base + ENG_UPDATE_CB_FLUSH_OFFSET, gnm_ctx);
        return;
    }

    if (flags & 0x20u) {
        eng_call_abi3(cpu, base + ENG_UPDATE_CB_FLAG20_OFFSET,
                      (uint64_t)(uintptr_t)(ctx + 0xb558u),
                      (uint64_t)(uintptr_t)ctx,
                      (uint64_t)(uintptr_t)bind);
    }
    if (flags & 0x40u) {
        eng_call_abi3(cpu, base + ENG_UPDATE_CB_FLAG40_OFFSET,
                      (uint64_t)(uintptr_t)(ctx + 0xb558u),
                      (uint64_t)(uintptr_t)ctx,
                      (uint64_t)(uintptr_t)bind);
    }

    const uint8_t kind = bind[0x38u];
    uint8_t *sub = bind + 0x18u;
    if ((uint32_t)(kind - 2u) < 3u) {
        if (rc_rsp != 0u) {
            a6 = engine_load_u32((const uint8_t *)(uintptr_t)(rc_rsp + 8u));
            a7 = engine_load_u32((const uint8_t *)(uintptr_t)(rc_rsp + 16u));
        }
        struct UpdateCbDesc {
            uint64_t src;
            uint32_t a6;
            uint32_t a7;
        } desc = {(uint64_t)(uintptr_t)src, a6, a7};
        eng_call_abi6(cpu, base + ENG_UPDATE_CB_KIND234_OFFSET,
                      gnm_ctx,
                      (uint64_t)(uintptr_t)sub,
                      (uint64_t)(uintptr_t)&desc,
                      (uint64_t)a3,
                      a4,
                      1u);
        eng_call_abi1(cpu, base + ENG_UPDATE_CB_FLUSH_OFFSET, gnm_ctx);
        return;
    }
    if (kind == 1u) {
        uint32_t off = 0u;
        uint32_t size = 0u;
        if (a4 != 0u) {
            const uint8_t *range = (const uint8_t *)(uintptr_t)a4;
            off = engine_load_u32(range + 0x00u);
            size = engine_load_u32(range + 0x0cu) - off;
        } else {
            size = engine_load_u32(sub + 0x14u);
        }
        const uint64_t aligned_size = ((uint64_t)size + 3ull) & 0x1fffffffcull;
        eng_call_abi5(cpu, base + ENG_UPDATE_CB_KIND1_OFFSET,
                      gnm_ctx,
                      (uint64_t)(uintptr_t)sub,
                      (uint64_t)(uintptr_t)src,
                      (uint64_t)off,
                      aligned_size);
        eng_call_abi1(cpu, base + ENG_UPDATE_CB_FLUSH_OFFSET, gnm_ctx);
    }
}

enum { ENG_OCC_MAX_DEPTH = 256u };

/* Exact equivalent of 0x2288250 (OcclusionNode::markChildrenInvisible). */
static void occ_mark_children_invisible_depth(uint8_t *node, uint32_t depth) {
    if (!node || depth >= ENG_OCC_MAX_DEPTH) return;
    if (engine_load_i32(node + 0x88u) == 0) return;
    engine_store_i32(node + 0x88u, 2);
    const uint64_t beg = engine_load_u64(node + 0x28u);
    const uint64_t end = engine_load_u64(node + 0x30u);
    const int32_t n = (int32_t)((end - beg) >> 3);
    for (int32_t i = 0; i < n; ++i) {
        const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x28u);
        uint8_t *child = (uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
        occ_mark_children_invisible_depth(child, depth + 1u);
    }
}
static void occ_mark_children_invisible_core(uint8_t *node) {
    occ_mark_children_invisible_depth(node, 0u);
}

/* Inlined exact equivalent of 0x22882b0 (called by 0x2287fc0). */
static void occ_mark_state6_recursive(uint8_t *node, uint32_t depth) {
    if (!node || depth >= ENG_OCC_MAX_DEPTH) return;
    if (engine_load_i32(node + 0x88u) == 0) return;
    engine_store_i32(node + 0x88u, 6);
    const uint64_t query = engine_load_u64(node + 0x80u);
    if (query != 0u) {
        const uint64_t owner = engine_load_u64(node + 0x10u);
        bb_guest_call_abi2((const void *)(uintptr_t)(g_engine_image_base + ENG_OCC_RELEASE_QUERY_OFFSET),
                       owner + 0x10u, query);
        engine_store_u64(node + 0x80u, 0u);
    }
    node[0x54u] = 1u;
    const uint64_t beg = engine_load_u64(node + 0x28u);
    const uint64_t end = engine_load_u64(node + 0x30u);
    const int32_t n = (int32_t)((end - beg) >> 3);
    for (int32_t i = 0; i < n; ++i) {
        const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x28u);
        uint8_t *child = (uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
        occ_mark_state6_recursive(child, depth + 1u);
    }
}

/* Inlined exact equivalent of 0x2287fc0 (OcclusionNode::markVisibleRecursive). */
static void occ_mark_visible_recursive(uint8_t *node, int mark_grandchildren) {
    engine_store_i32(node + 0x48u, 0);
    const uint64_t beg = engine_load_u64(node + 0x28u);
    const uint64_t end = engine_load_u64(node + 0x30u);
    const int32_t n = (int32_t)((end - beg) >> 3);
    engine_store_i32(node + 0x88u, 3);
    for (int32_t i = 0; i < n; ++i) {
        const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x28u);
        uint8_t *child = (uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
        if (!child || engine_load_i32(child + 0x88u) == 0) continue;
        engine_store_i32(child + 0x88u, 7);
        const uint64_t cq = engine_load_u64(child + 0x80u);
        if (cq != 0u) {
            const uint64_t owner = engine_load_u64(child + 0x10u);
            bb_guest_call_abi2((const void *)(uintptr_t)(g_engine_image_base + ENG_OCC_RELEASE_QUERY_OFFSET),
                           owner + 0x10u, cq);
            engine_store_u64(child + 0x80u, 0u);
        }
        child[0x54u] = 1u;
        if (mark_grandchildren) {
            const uint64_t gbeg = engine_load_u64(child + 0x28u);
            const uint64_t gend = engine_load_u64(child + 0x30u);
            const int32_t gn = (int32_t)((gend - gbeg) >> 3);
            for (int32_t j = 0; j < gn; ++j) {
                const uint8_t *garr = (const uint8_t *)(uintptr_t)engine_load_u64(child + 0x28u);
                uint8_t *gc = (uint8_t *)(uintptr_t)engine_load_u64(garr + (size_t)j * 8u);
                occ_mark_state6_recursive(gc, 0u);
            }
        }
    }
}

/* Fast-path inline of 0x2286bf0 (std::vector<OcclusionNode*>::push_back) for local &node. */
static inline void occ_push_node(uint8_t *vec, uint8_t *node) {
    const uint64_t end = engine_load_u64(vec + 0x10u);
    const uint64_t cap = engine_load_u64(vec + 0x18u);
    if (end != 0u && end != cap) {
        engine_store_u64((uint8_t *)(uintptr_t)end, (uint64_t)(uintptr_t)node);
        engine_store_u64(vec + 0x10u, end + 8u);
        return;
    }
    uint64_t tmp = (uint64_t)(uintptr_t)node;
    bb_guest_call_abi2((const void *)(uintptr_t)(g_engine_image_base + ENG_OCC_PUSH_BACK_OFFSET),
                   (uint64_t)(uintptr_t)vec,
                   (uint64_t)(uintptr_t)&tmp);
}

static int occ_aabb_outside_camera(const float center[4], const float extent[4],
                                   const uint8_t *mgr, const uint8_t *ctx) {
    const uint8_t *cam_obj = (const uint8_t *)(uintptr_t)engine_load_u64(ctx + 0x00u);
    const float radius = engine_load_f32(mgr + 0xb0u);
    const float r2 = radius * radius;
    float dist_sq = 0.0f;
#if defined(__ARM_NEON)
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const float32x4_t w_one = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t c = vld1q_f32(center);
    const float32x4_t e = vld1q_f32(extent);
    const uint32x4_t bmin_i = vandq_u32(vreinterpretq_u32_f32(vsubq_f32(c, e)), xyz_mask);
    const uint32x4_t bmax_i = vandq_u32(vreinterpretq_u32_f32(vaddq_f32(c, e)), xyz_mask);
    const float32x4_t bmin = vreinterpretq_f32_u32(vorrq_u32(bmin_i, vreinterpretq_u32_f32(w_one)));
    const float32x4_t bmax = vreinterpretq_f32_u32(vorrq_u32(bmax_i, vreinterpretq_u32_f32(w_one)));
    const uint32x4_t cam_raw = engine_load_u32x4(cam_obj + 0x80u);
    const float32x4_t cam = vreinterpretq_f32_u32(
        vorrq_u32(vandq_u32(cam_raw, xyz_mask), vreinterpretq_u32_f32(w_one)));
    const float32x4_t d_lo = vsubq_f32(cam, bmin);
    const float32x4_t d_hi = vsubq_f32(cam, bmax);
    const uint32x4_t m_lo = vcltq_f32(cam, bmin);
    const uint32x4_t m_hi = vcltq_f32(bmax, cam);
    const uint32x4_t lo_sel = vandq_u32(vreinterpretq_u32_f32(d_lo), m_lo);
    const uint32x4_t hi_sel = vandq_u32(vreinterpretq_u32_f32(d_hi), m_hi);
    const float32x4_t delta = vreinterpretq_f32_u32(vorrq_u32(hi_sel, vbicq_u32(lo_sel, m_hi)));
    const float32x4_t sq = vmulq_f32(delta, delta);
    float s[4];
    vst1q_f32(s, sq);
    dist_sq = (s[0] + s[1]) + s[2];
#else
    float cam_f[4];
    memcpy(cam_f, cam_obj + 0x80u, 16u);
    float s[3];
    for (int k = 0; k < 3; ++k) {
        const float bmin = center[k] - extent[k];
        const float bmax = center[k] + extent[k];
        const float d_lo = cam_f[k] - bmin;
        const float d_hi = cam_f[k] - bmax;
        const int is_lo = (cam_f[k] < bmin);
        const int is_hi = (bmax < cam_f[k]);
        const float delta = is_hi ? d_hi : (is_lo ? d_lo : 0.0f);
        s[k] = delta * delta;
    }
    dist_sq = (s[0] + s[1]) + s[2];
#endif
    return dist_sq > r2;
}

/* Exact equivalent of 0x2287920 (OcclusionNode::updateQueryState). */
static void occ_update_query_state_depth(uint8_t *node, uint8_t *ctx, uint32_t depth) {
    if (!node || !ctx || depth >= ENG_OCC_MAX_DEPTH) return;
    uint8_t *mgr = (uint8_t *)(uintptr_t)engine_load_u64(node + 0x18u);
    if (!mgr) return;

    float center[4];
    float extent[4];
#if defined(__ARM_NEON)
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t a = engine_load_f32x4(node + 0x90u);
    const float32x4_t b = engine_load_f32x4(node + 0xa0u);
    const float32x4_t diff = vsubq_f32(b, a);
    const float32x4_t rad_v = vreinterpretq_f32_u32(
        vandq_u32(vreinterpretq_u32_f32(vmulq_f32(diff, half)), xyz_mask));
    const float32x4_t rad_sq = vmulq_f32(rad_v, rad_v);
    float rs[4];
    vst1q_f32(rs, rad_sq);
    engine_store_f32(node + 0xb0u, sqrtf((rs[0] + rs[1]) + (rs[2] + rs[3])));
    const float32x4_t c = vmulq_f32(vaddq_f32(a, b), half);
    vst1q_f32(center, c);
    engine_store_f32x4(node + 0x60u, c);
    const float32x4_t pad = vdupq_n_f32(engine_load_f32(mgr + 0xa0u));
    const float scale = engine_load_f32(mgr + 0x9cu) * 0.5f;
    const float32x4_t ext = vmulq_f32(vaddq_f32(diff, pad), vdupq_n_f32(scale));
    vst1q_f32(extent, ext);
    engine_store_f32x4(node + 0x70u, ext);
#else
    float a[4], b[4], diff[4], rs[4];
    memcpy(a, node + 0x90u, 16u);
    memcpy(b, node + 0xa0u, 16u);
    const float pad = engine_load_f32(mgr + 0xa0u);
    const float scale = engine_load_f32(mgr + 0x9cu) * 0.5f;
    for (int k = 0; k < 4; ++k) {
        diff[k] = b[k] - a[k];
        const float rv = (k < 3) ? (diff[k] * 0.5f) : 0.0f;
        rs[k] = rv * rv;
        center[k] = (a[k] + b[k]) * 0.5f;
        extent[k] = (diff[k] + pad) * scale;
    }
    engine_store_f32(node + 0xb0u, sqrtf((rs[0] + rs[1]) + (rs[2] + rs[3])));
    memcpy(node + 0x60u, center, 16u);
    memcpy(node + 0x70u, extent, 16u);
#endif

    const uint64_t base = g_engine_image_base;
    const int32_t state = engine_load_i32(node + 0x88u);
    switch (state) {
    case 1: {
        if (occ_aabb_outside_camera(center, extent, mgr, ctx)) {
            uint8_t *query = (uint8_t *)(uintptr_t)engine_load_u64(node + 0x80u);
            if (query != NULL && engine_load_i32(query + 0x18u) == 4) {
                const uint64_t ts = engine_load_u64(query + 0x20u);
                engine_store_i32(query + 0x18u, 0);
                engine_store_u64(query + 0x20u, 0u);
                const uint64_t thresh = (uint64_t)engine_load_u32(
                    (const uint8_t *)(uintptr_t)(base + ENG_OCC_GLOBAL_TS_THRESH_OFFSET));
                if (ts > thresh) {
                    occ_mark_visible_recursive(node, 1);
                    break;
                }
            }
            occ_push_node(mgr + 0x320u, node);
            break;
        }
        occ_mark_visible_recursive(node, 1);
        break;
    }
    case 2:
    case 6:
        return;
    case 3: {
        const uint64_t beg = engine_load_u64(node + 0x28u);
        const uint64_t end = engine_load_u64(node + 0x30u);
        const int32_t n = (int32_t)((end - beg) >> 3);
        const uint8_t *arr = (const uint8_t *)(uintptr_t)beg;
        for (int32_t i = 0; i < n; ++i) {
            const uint8_t *child = (const uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
            if (!child) continue;
            const uint8_t *cmgr = (const uint8_t *)(uintptr_t)engine_load_u64(child + 0x18u);
            if (!cmgr) continue;
            if (engine_load_i32(child + 0x4cu) > engine_load_i32(cmgr + 0x178u) ||
                engine_load_i32(child + 0x88u) > 2) {
                engine_store_i32(node + 0x48u, 0);
                goto recurse_children;
            }
        }
        {
            const int32_t old = engine_load_i32(node + 0x48u);
            engine_store_i32(node + 0x48u, (int32_t)((uint32_t)old + 1u));
            const int32_t s3_thresh = engine_load_i32(
                (const uint8_t *)(uintptr_t)(base + ENG_OCC_GLOBAL_S3_THRESH_OFFSET));
            if (old >= s3_thresh && occ_aabb_outside_camera(center, extent, mgr, ctx)) {
                engine_store_i32(node + 0x48u, 0);
                const uint8_t *query = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x80u);
                int32_t next_state = 4;
                if (query != NULL) {
                    const int32_t qs = engine_load_i32(query + 0x18u);
                    if (qs == 1 || qs == 2 || qs == 3) next_state = 7;
                }
                occ_push_node(mgr + 0x320u, node);
                engine_store_i32(node + 0x88u, next_state);
            }
        }
        break;
    }
    case 4:
    case 5: {
        const int mark_gc = (state != 4);
        if (occ_aabb_outside_camera(center, extent, mgr, ctx)) {
            uint8_t *query = (uint8_t *)(uintptr_t)engine_load_u64(node + 0x80u);
            if (query != NULL && engine_load_i32(query + 0x18u) == 4) {
                const uint64_t ts = engine_load_u64(query + 0x20u);
                engine_store_i32(query + 0x18u, 0);
                engine_store_u64(query + 0x20u, 0u);
                const uint64_t thresh = (uint64_t)engine_load_u32(
                    (const uint8_t *)(uintptr_t)(base + ENG_OCC_GLOBAL_TS_THRESH_OFFSET));
                if (ts > thresh) {
                    occ_mark_visible_recursive(node, mark_gc);
                    break;
                }
                occ_push_node(mgr + 0x320u, node);
                engine_store_i32(node + 0x88u, 1);
                if (engine_load_i32(node + 0x8cu) == 1 && mgr[0x176u] != 0u) {
                    const int32_t frame_off = engine_load_i32(
                        (const uint8_t *)(uintptr_t)(base + ENG_OCC_GLOBAL_FRAME_OFFSET));
                    const int32_t target = (int32_t)((uint32_t)engine_load_i32(mgr + 0x178u) +
                                                     (uint32_t)frame_off);
                    const int32_t cur = engine_load_i32(node + 0x4cu);
                    engine_store_i32(node + 0x4cu, (cur >= target) ? cur : target);
                }
                const uint64_t beg = engine_load_u64(node + 0x28u);
                const uint64_t end = engine_load_u64(node + 0x30u);
                const int32_t n = (int32_t)((end - beg) >> 3);
                for (int32_t i = 0; i < n; ++i) {
                    const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x28u);
                    uint8_t *child = (uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
                    occ_mark_children_invisible_core(child);
                }
                break;
            }
            occ_push_node(mgr + 0x320u, node);
            break;
        }
        occ_mark_visible_recursive(node, mark_gc);
        break;
    }
    case 7: {
        if (!occ_aabb_outside_camera(center, extent, mgr, ctx)) {
            occ_mark_visible_recursive(node, 1);
            return;
        }
        const uint8_t *query = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x80u);
        if (query == NULL) {
            occ_push_node(mgr + 0x320u, node);
            engine_store_i32(node + 0x88u, 5);
            break;
        }
        const int32_t qs = engine_load_i32(query + 0x18u);
        occ_push_node(mgr + 0x320u, node);
        if (qs == 1 || qs == 2 || qs == 3) return;
        engine_store_i32(node + 0x88u, 5);
        break;
    }
    default:
        return;
    }

recurse_children: {
    const uint64_t beg = engine_load_u64(node + 0x28u);
    const uint64_t end = engine_load_u64(node + 0x30u);
    const int32_t n = (int32_t)((end - beg) >> 3);
    for (int32_t i = 0; i < n; ++i) {
        const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x28u);
        uint8_t *child = (uint8_t *)(uintptr_t)engine_load_u64(arr + (size_t)i * 8u);
        occ_update_query_state_depth(child, ctx, depth + 1u);
    }
}
}
static void occ_update_query_state_core(uint8_t *node, uint8_t *ctx) {
    occ_update_query_state_depth(node, ctx, 0u);
}

/* Inlined exact equivalent of 0x0e43610. */
static inline uint64_t gparam_get_param_array(const uint8_t *obj, int32_t idx,
                                              uint8_t *out_count) {
    const uint64_t beg = engine_load_u64(obj + 0xa0u);
    const uint64_t end = engine_load_u64(obj + 0xa8u);
    const int64_t len = (int64_t)(end - beg) >> 3;
    if ((uint64_t)(int64_t)idx >= (uint64_t)len) return 0u;
    const uint64_t entry = engine_load_u64(
        (const uint8_t *)(uintptr_t)(beg + (size_t)(int64_t)idx * 8u));
    if (!entry) return 0u;
    *out_count = *(const uint8_t *)(uintptr_t)(entry + 0x20u);
    return engine_load_u64((const uint8_t *)(uintptr_t)(entry + 0x10u));
}

static inline float gparam_compute_weight(float num, float denom) {
    if (0.0f >= denom) return 1.0f;
    const float ratio = num / denom;
    if (0.0f > ratio) return 0.0f;
    return (1.0f < ratio) ? 1.0f : ratio;
}

static inline const uint8_t *gparam_find_key_node(const uint8_t *obj, uint32_t key) {
    uint64_t node = engine_load_u64(obj + 0x30u);
    while (node != 0u) {
        const uint8_t *np = (const uint8_t *)(uintptr_t)node;
        if (engine_load_u32(np + 0x18u) == key) return np;
        node = engine_load_u64(np + 0x10u);
    }
    return NULL;
}

static void gparam_dispatch_lerp(uint64_t target_fn, uint64_t obj, uint32_t key,
                                 uint64_t src_addr, uint64_t dst_addr, float w) {
    const uint64_t base = g_engine_image_base;
    const uint64_t off = target_fn - base;
    const uint8_t *objp = (const uint8_t *)(uintptr_t)obj;
    const uint8_t *src = (const uint8_t *)(uintptr_t)src_addr;
    uint8_t *dst = (uint8_t *)(uintptr_t)dst_addr;

    if (off == ENG_LERP_F32_OFFSET && (g_gparam_lerp_mask & (1u << 0))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        float res;
        if (0.0f >= w) {
            res = engine_load_f32(src);
        } else {
            const float target = engine_load_f32(np + 0x1cu);
            if (w >= 1.0f) {
                res = target;
            } else {
                res = (target * w) + (engine_load_f32(src) * (1.0f - w));
            }
        }
        engine_store_f32(dst, res);
        return;
    }
    if (off == ENG_LERP_F4_OFFSET && (g_gparam_lerp_mask & (1u << 1))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        if (0.0f >= w) {
            memcpy(dst, src, 16u);
        } else if (w >= 1.0f) {
            memcpy(dst, np + 0x20u, 16u);
        } else {
#if defined(__ARM_NEON)
            const float32x4_t t = engine_load_f32x4(np + 0x20u);
            const float32x4_t s = engine_load_f32x4(src);
            const float32x4_t r = vaddq_f32(vmulq_f32(t, vdupq_n_f32(w)),
                                            vmulq_f32(s, vdupq_n_f32(1.0f - w)));
            engine_store_f32x4(dst, r);
#else
            float t[4], s[4], r[4];
            memcpy(t, np + 0x20u, 16u);
            memcpy(s, src, 16u);
            const float inv = 1.0f - w;
            for (int k = 0; k < 4; ++k) r[k] = (t[k] * w) + (s[k] * inv);
            memcpy(dst, r, 16u);
#endif
        }
        return;
    }
    if (off == ENG_LERP_U32_OFFSET && (g_gparam_lerp_mask & (1u << 2))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        uint32_t res;
        if (0.0f >= w) {
            res = engine_load_u32(src);
        } else {
            const uint32_t target = engine_load_u32(np + 0x1cu);
            if (w >= 1.0f) {
                res = target;
            } else {
                const float tf = (float)target;
                const float sf = (float)engine_load_u32(src);
                res = x86_cvttss2si64_lo32((tf * w) + (sf * (1.0f - w)));
            }
        }
        engine_store_u32(dst, res);
        return;
    }
    if (off == ENG_LERP_U8_COPY_OFFSET && (g_gparam_lerp_mask & (1u << 3))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        dst[0] = np[0x1cu];
        return;
    }
    if (off == ENG_LERP_I32_OFFSET && (g_gparam_lerp_mask & (1u << 4))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        int32_t res;
        if (0.0f >= w) {
            res = engine_load_i32(src);
        } else {
            const int32_t target = engine_load_i32(np + 0x1cu);
            if (w >= 1.0f) {
                res = target;
            } else {
                const float tf = (float)target;
                const float sf = (float)engine_load_i32(src);
                res = x86_cvttss2si32((tf * w) + (sf * (1.0f - w)));
            }
        }
        engine_store_i32(dst, res);
        return;
    }
    if (off == ENG_LERP_U8_OFFSET && (g_gparam_lerp_mask & (1u << 5))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        uint8_t res;
        if (0.0f >= w) {
            res = src[0];
        } else {
            const uint8_t target = np[0x1cu];
            if (w >= 1.0f) {
                res = target;
            } else {
                const float tf = (float)target;
                const float sf = (float)src[0];
                res = (uint8_t)(uint32_t)x86_cvttss2si32((tf * w) + (sf * (1.0f - w)));
            }
        }
        dst[0] = res;
        return;
    }
    if (off == ENG_LERP_I16_OFFSET && (g_gparam_lerp_mask & (1u << 6))) {
        const uint8_t *np = gparam_find_key_node(objp, key);
        if (!np) return;
        uint16_t res;
        if (0.0f >= w) {
            res = engine_load_u16(src);
        } else {
            const int16_t target = engine_load_i16(np + 0x1cu);
            if (w >= 1.0f) {
                res = (uint16_t)target;
            } else {
                const float tf = (float)target;
                const float sf = (float)engine_load_i16(src);
                res = (uint16_t)(uint32_t)x86_cvttss2si32((tf * w) + (sf * (1.0f - w)));
            }
        }
        engine_store_u16(dst, res);
        return;
    }

    const uint64_t gpr[6] = {obj, (uint64_t)key, src_addr, dst_addr, 0u, 0u};
    uint8_t xmm[8][16];
    memset(xmm, 0, sizeof(xmm));
    memcpy(xmm[0], &w, sizeof(w));
    uint64_t out_gpr[2] = {0u, 0u};
    uint8_t out_xmm[2][16];
    memset(out_xmm, 0, sizeof(out_xmm));
    bbcpu_call_full((uintptr_t)target_fn, gpr, xmm, out_gpr, out_xmm);
}

/* Exact equivalent of 0x21880a0 (FD4::GparamBlendWorker). */
static void gparam_blend_worker_core(BbCpu *cpu, uint8_t *self, const uint8_t *range) {
    const uint64_t base = g_engine_image_base;
    int32_t idx = engine_load_i32(range + 0x00u);
    const int32_t end_idx = engine_load_i32(range + 0x04u);

    for (; idx < end_idx; ++idx) {
        const uint64_t vec_beg = engine_load_u64(self + 0x10u);
        const uint64_t vec_end = engine_load_u64(self + 0x18u);
        const int64_t vec_len = (int64_t)(vec_end - vec_beg) >> 3;
        if ((uint64_t)(int64_t)idx >= (uint64_t)vec_len) {
            eng_call_abi1(cpu, base + ENG_GPARAM_OOB_THROW_OFFSET,
                          base + ENG_STR_BAD_VEC_SUBSCRIPT_OFFSET);
            return;
        }

        uint8_t *item = (uint8_t *)(uintptr_t)engine_load_u64(
            (const uint8_t *)(uintptr_t)(vec_beg + (size_t)(int64_t)idx * 8u));
        if (item[0x28u] == 0u) continue;

        float w1;
        if (item[0x09u] != 0u) {
            const float elapsed = engine_load_f32(item + 0x0cu) + engine_load_f32(self + 0x40u);
            engine_store_f32(item + 0x0cu, elapsed);
            const float dur = engine_load_f32(item + 0x10u);
            if (elapsed > dur) {
                engine_store_u32(item + 0x0cu, 0u);
                engine_store_u32(item + 0x10u, 0u);
                item[0x09u] = 0u;
                w1 = 1.0f;
            } else {
                w1 = gparam_compute_weight(elapsed, dur);
            }
        } else {
            w1 = gparam_compute_weight(engine_load_f32(item + 0x0cu),
                                       engine_load_f32(item + 0x10u));
        }
        if (item[0x14u] != 0u) {
            w1 = engine_load_f32(item + 0x18u);
        }

        const uint32_t k1 = engine_load_u32(item + 0x1cu);
        const uint32_t k2 = engine_load_u32(item + 0x20u);
        const uint32_t param_a = engine_load_u32(item + 0x24u);

        const uint8_t *map1 = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x30u);
        const uint64_t node1 = dinkum_find_u32(map1, k1);
        if (node1 == engine_load_u64(map1 + 0x08u)) continue;

        const uint8_t *map2 = (const uint8_t *)(uintptr_t)(node1 + 0x18u);
        const uint64_t node2 = dinkum_find_u32(map2, k2);
        if (node2 == engine_load_u64(map2 + 0x08u)) continue;

        uint8_t did_update = 0u;
        for (uint64_t slot = 0u; slot < 0x11u; ++slot) {
            const uint8_t *ent = (const uint8_t *)(uintptr_t)(node2 + slot * 24u);
            const uint8_t flag59 = ent[0x20u];
            const float w2 = gparam_compute_weight(engine_load_f32(ent + 0x24u),
                                                   engine_load_f32(ent + 0x28u));
            const uint64_t k3 = engine_load_u64(ent + 0x18u);

            const uint8_t *map3 = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x38u);
            const uint64_t node3 = dinkum_find_u64_masked_hash(map3, k3);
            if (node3 == engine_load_u64(map3 + 0x08u)) continue;

            uint8_t arr_count = 0u;
            const uint8_t *table_obj = (const uint8_t *)(uintptr_t)engine_load_u64(
                (const uint8_t *)(uintptr_t)(node3 + 0x418u));
            const uint64_t arr = gparam_get_param_array(table_obj, (int32_t)k1, &arr_count);
            if (arr == 0u) continue;

            if (item[0x38u] != 0u) {
                const uint32_t n = engine_load_u32(item + 0x2cu);
                for (uint32_t i = 0u; i < n; ++i) {
                    const uint64_t recs = engine_load_u64(item + 0x30u);
                    const uint8_t *rec = (const uint8_t *)(uintptr_t)(recs + 8u + (size_t)i * 0x28u);
                    const uint64_t arg3 = engine_load_u64(rec + 0x10u);
                    const uint64_t arg2 = engine_load_u64(rec + 0x08u);
                    if (arg3 == 0u || arg2 == 0u || rec[0x1cu] == 0u) continue;
                    const uint32_t obj_idx = engine_load_u32(rec + 0x00u);
                    if ((uint32_t)arr_count <= obj_idx) continue;
                    const uint64_t obj = engine_load_u64(
                        (const uint8_t *)(uintptr_t)(arr + (size_t)obj_idx * 8u));
                    if (obj == 0u) continue;
                    const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)obj);
                    const uint64_t fn68 = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x68u));
                    eng_call_abi3(cpu, (uintptr_t)fn68, obj, (uint64_t)param_a, arg2);
                    did_update = 1u;
                }
            }

            const uint32_t n = engine_load_u32(item + 0x2cu);
            for (uint32_t i = 0u; i < n; ++i) {
                const uint64_t recs = engine_load_u64(item + 0x30u);
                const uint8_t *rec = (const uint8_t *)(uintptr_t)(recs + (size_t)i * 0x28u);
                const uint64_t src_addr = engine_load_u64(rec + 0x18u);
                const uint64_t dst_addr = engine_load_u64(rec + 0x10u);
                if (src_addr == 0u || dst_addr == 0u || rec[0x24u] == 0u) continue;
                const uint32_t obj_idx = engine_load_u32(rec + 0x08u);
                if ((uint32_t)arr_count <= obj_idx) continue;
                const uint64_t obj = engine_load_u64(
                    (const uint8_t *)(uintptr_t)(arr + (size_t)obj_idx * 8u));
                if (obj == 0u) continue;
                const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)obj);
                const uint64_t fn88 = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x88u));
                if (flag59 != 0u) {
                    gparam_dispatch_lerp(fn88, obj, param_a, src_addr, dst_addr, w2);
                    did_update = 1u;
                } else {
                    gparam_dispatch_lerp(fn88, obj, param_a, src_addr, dst_addr, w1);
                }
            }

            item[0x40u] = did_update & 1u;
            item[0x38u] = 0u;
        }
    }
}

/* Exact equivalent of 0x22928a0 (Frustum::testAABB). */
static uint32_t frustum_test_aabb_core(const uint8_t *frustum, const uint8_t *aabb) {
#if defined(__ARM_NEON)
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const uint32x4_t w_one_u = {0u, 0u, 0u, 0x3f800000u};
    const float32x4_t zero = vdupq_n_f32(0.0f);

    const float32x4_t fmax = engine_load_f32x4(frustum + 0x230u);
    const float32x4_t fmin = engine_load_f32x4(frustum + 0x220u);
    const float32x4_t raw_min = engine_load_f32x4(aabb + 0x00u);
    const float32x4_t raw_max = engine_load_f32x4(aabb + 0x10u);

    const uint32x4_t out_mask = vandq_u32(
        vorrq_u32(vcltq_f32(fmax, raw_min), vcltq_f32(raw_max, fmin)), xyz_mask);
    if (vmaxvq_u32(out_mask) != 0u) return 0u;

    const float32x4_t bmin = vreinterpretq_f32_u32(
        vorrq_u32(vandq_u32(vreinterpretq_u32_f32(raw_min), xyz_mask), w_one_u));
    const float32x4_t bmax = vreinterpretq_f32_u32(
        vorrq_u32(vandq_u32(vreinterpretq_u32_f32(raw_max), xyz_mask), w_one_u));

    uint32_t partial = 0u;
    for (int i = 0; i < 6; ++i) {
        const float32x4_t plane = engine_load_f32x4(frustum + 0x160u + (size_t)i * 0x10u);
        const float32x4_t p_xyz = vreinterpretq_f32_u32(
            vandq_u32(vreinterpretq_u32_f32(plane), xyz_mask));
        const uint32x4_t ge0 = vcleq_f32(zero, p_xyz);

        const float32x4_t p_pos = vbslq_f32(ge0, bmin, bmax);
        const float32x4_t prod = vmulq_f32(plane, p_pos);
        float f[4];
        vst1q_f32(f, prod);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) return 0u;

        const float32x4_t p_neg = vbslq_f32(ge0, bmax, bmin);
        const float32x4_t prod2 = vmulq_f32(plane, p_neg);
        vst1q_f32(f, prod2);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) partial = 1u;
    }
    return 2u - partial;
#else
    float fmax[4], fmin[4], raw_min[4], raw_max[4];
    memcpy(fmax, frustum + 0x230u, 16u);
    memcpy(fmin, frustum + 0x220u, 16u);
    memcpy(raw_min, aabb + 0x00u, 16u);
    memcpy(raw_max, aabb + 0x10u, 16u);
    for (int k = 0; k < 3; ++k) {
        if (fmax[k] < raw_min[k] || raw_max[k] < fmin[k]) return 0u;
    }
    const float bmin[4] = {raw_min[0], raw_min[1], raw_min[2], 1.0f};
    const float bmax[4] = {raw_max[0], raw_max[1], raw_max[2], 1.0f};
    uint32_t partial = 0u;
    for (int i = 0; i < 6; ++i) {
        float plane[4], f[4];
        memcpy(plane, frustum + 0x160u + (size_t)i * 0x10u, 16u);
        int ge0[4];
        for (int k = 0; k < 3; ++k) ge0[k] = (0.0f <= plane[k]);
        ge0[3] = 1;
        for (int k = 0; k < 4; ++k) f[k] = plane[k] * (ge0[k] ? bmin[k] : bmax[k]);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) return 0u;
        for (int k = 0; k < 4; ++k) f[k] = plane[k] * (ge0[k] ? bmax[k] : bmin[k]);
        if (0.0f < ((f[0] + f[1]) + (f[2] + f[3]))) partial = 1u;
    }
    return 2u - partial;
#endif
}

/* Exact equivalent of 0x22e7140 (FD4::GparamTable::lookupEntry). */
static uint64_t gparam_table_lookup_core(uint8_t *tbl, const uint8_t *key_ptr) {
    uint32_t k1 = engine_load_u32(key_ptr + 0x00u);
    uint32_t k2 = engine_load_u32(key_ptr + 0x04u);
    if (k1 == 0xffffffffu && k2 == 0xffffffffu) {
        k1 = 1u;
        k2 = 0u;
    }

    const uint8_t *outer_map = tbl + 0x310u;
    const uint64_t outer_end = engine_load_u64(outer_map + 0x08u);
    const uint64_t outer_node = dinkum_find_u32(outer_map, k1);
    if (outer_node != outer_end) {
        const uint8_t *inner_map =
            (const uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(outer_node + 0x18u));
        const uint64_t inner_node = dinkum_find_u32(inner_map, k2);
        if (inner_node != engine_load_u64(inner_map + 0x08u)) {
            return engine_load_u64((const uint8_t *)(uintptr_t)(inner_node + 0x18u));
        }
    }

    /* Fallback lookup for (1, 0). */
    const uint64_t fb_outer = dinkum_find_u32(outer_map, 1u);
    if (fb_outer != outer_end) {
        const uint8_t *inner_map =
            (const uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(fb_outer + 0x18u));
        const uint64_t inner_end = engine_load_u64(inner_map + 0x08u);
        uint64_t stop = inner_end;
        const uint64_t first = dinkum_bucket_first(inner_map, dinkum_hash_u64(0u), &stop);
        if (first != inner_end && first != stop &&
            engine_load_u32((const uint8_t *)(uintptr_t)(first + 0x10u)) == 0u) {
            return engine_load_u64((const uint8_t *)(uintptr_t)(first + 0x18u));
        }
    }

    return (uint64_t)(uintptr_t)(tbl + 0x670u);
}

static ABI uint32_t native_frustum_test_plane(const void *frustum, const void *mask_ptr) {
    atomic_fetch_add_explicit(&g_frustum_test_calls, 1u, memory_order_relaxed);
    return frustum_test_plane_core((const uint8_t *)frustum, (const uint8_t *)mask_ptr);
}

static void native_frustum_test_plane_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_frustum_test_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)frustum_test_plane_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                   (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_mat_apply_textures(void *mat, void *target) {
    atomic_fetch_add_explicit(&g_mat_apply_tex_calls, 1u, memory_order_relaxed);
    mat_apply_textures_core((uint8_t *)mat, (uint8_t *)target);
}

static void native_mat_apply_textures_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_apply_tex_calls, 1u, memory_order_relaxed);
    mat_apply_textures_core((uint8_t *)(uintptr_t)regs->r[7],
                            (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_update_const_buf(void *ctx, const void *stage_tbl, void *bind,
                                        uint32_t a3, uint64_t a4, const void *src,
                                        uint32_t a6, uint32_t a7) {
    atomic_fetch_add_explicit(&g_update_cb_calls, 1u, memory_order_relaxed);
    update_const_buf_core(NULL, (uint8_t *)ctx, (const uint8_t *)stage_tbl, (uint8_t *)bind,
                          a3, a4, src, a6, a7, 0u);
}

static void native_update_const_buf_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_update_cb_calls, 1u, memory_order_relaxed);
    update_const_buf_core(cpu,
                          (uint8_t *)(uintptr_t)regs->r[7],
                          (const uint8_t *)(uintptr_t)regs->r[6],
                          (uint8_t *)(uintptr_t)regs->r[2],
                          (uint32_t)regs->r[1],
                          regs->r[8],
                          (const void *)(uintptr_t)regs->r[9],
                          0u, 0u, regs->r[4]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_occ_mark_invis(void *node) {
    atomic_fetch_add_explicit(&g_occ_mark_invis_calls, 1u, memory_order_relaxed);
    occ_mark_children_invisible_core((uint8_t *)node);
}

static void native_occ_mark_invis_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_occ_mark_invis_calls, 1u, memory_order_relaxed);
    occ_mark_children_invisible_core((uint8_t *)(uintptr_t)regs->r[7]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_occ_update_query_state(void *node, void *ctx) {
    atomic_fetch_add_explicit(&g_occ_update_calls, 1u, memory_order_relaxed);
    occ_update_query_state_core((uint8_t *)node, (uint8_t *)ctx);
}

static void native_occ_update_query_state_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_occ_update_calls, 1u, memory_order_relaxed);
    occ_update_query_state_core((uint8_t *)(uintptr_t)regs->r[7],
                                (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_gparam_blend_worker(void *self, const void *range) {
    atomic_fetch_add_explicit(&g_gparam_blend_calls, 1u, memory_order_relaxed);
    gparam_blend_worker_core(NULL, (uint8_t *)self, (const uint8_t *)range);
}

static void native_gparam_blend_worker_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_gparam_blend_calls, 1u, memory_order_relaxed);
    gparam_blend_worker_core(cpu,
                             (uint8_t *)(uintptr_t)regs->r[7],
                             (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI uint64_t native_alloc_bucket(void *pool, uint64_t *handle, uint64_t size) {
    atomic_fetch_add_explicit(&g_alloc_bucket_calls, 1u, memory_order_relaxed);
    return alloc_bucket_core(NULL, (uint8_t *)pool, handle, size);
}

static void native_alloc_bucket_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_alloc_bucket_calls, 1u, memory_order_relaxed);
    regs->r[0] = alloc_bucket_core(cpu,
                                   (uint8_t *)(uintptr_t)regs->r[7],
                                   (uint64_t *)(uintptr_t)regs->r[6],
                                   regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI uint32_t native_frustum_test_aabb(const void *frustum, const void *aabb) {
    atomic_fetch_add_explicit(&g_frustum_aabb_calls, 1u, memory_order_relaxed);
    return frustum_test_aabb_core((const uint8_t *)frustum, (const uint8_t *)aabb);
}

static void native_frustum_test_aabb_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_frustum_aabb_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)frustum_test_aabb_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                  (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI uint64_t native_gparam_table_lookup(void *tbl, const void *key_ptr) {
    atomic_fetch_add_explicit(&g_gparam_lookup_calls, 1u, memory_order_relaxed);
    return gparam_table_lookup_core((uint8_t *)tbl, (const uint8_t *)key_ptr);
}

static void native_gparam_table_lookup_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_gparam_lookup_calls, 1u, memory_order_relaxed);
    regs->r[0] = gparam_table_lookup_core((uint8_t *)(uintptr_t)regs->r[7],
                                          (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x0ec9ec0 (CG::CullVolume::testSphere).
 * Returns 0 (outside), 1 (intersecting), or 2 (inside; also 2 when plane count == 0).
 * Matches exact vmulps + 2x vhaddps dot reduction and IEEE sign-bit flip on radius. */
static uint32_t cull_volume_test_sphere_core(const uint8_t *vol, const uint8_t *sphere) {
    const uint32_t count = engine_load_u32(vol + 0x10u);
    if (count == 0u) return 2u;

    const uint8_t *planes = (const uint8_t *)(uintptr_t)engine_load_u64(vol + 0x18u);
#if defined(__ARM_NEON)
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const float32x4_t w_one = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t raw = engine_load_f32x4(sphere);
    const float32x4_t center = vaddq_f32(
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(raw), xyz_mask)),
        w_one);
    const float radius = vgetq_lane_f32(raw, 3);
    const float neg_radius = engine_neg_f32(radius);

    uint32_t partial = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const float32x4_t prod = vmulq_f32(center, engine_load_f32x4(planes + (size_t)i * 0x10u));
        const float32x4_t h1 = vpaddq_f32(prod, prod);
        const float32x4_t h2 = vpaddq_f32(h1, h1);
        const float dot = vgetq_lane_f32(h2, 0);
        if (dot > radius) return 0u;
        if (dot > neg_radius) partial = 1u;
    }
    return 2u - partial;
#else
    float raw[4];
    memcpy(raw, sphere, 16u);
    const float center[4] = {raw[0], raw[1], raw[2], 1.0f};
    const float radius = raw[3];
    const float neg_radius = engine_neg_f32(radius);

    uint32_t partial = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        float plane[4];
        memcpy(plane, planes + (size_t)i * 0x10u, 16u);
        const float p0 = center[0] * plane[0];
        const float p1 = center[1] * plane[1];
        const float p2 = center[2] * plane[2];
        const float p3 = center[3] * plane[3];
        const float dot = (p0 + p1) + (p2 + p3);
        if (dot > radius) return 0u;
        if (dot > neg_radius) partial = 1u;
    }
    return 2u - partial;
#endif
}

static ABI uint32_t native_cull_volume_test_sphere(const void *vol, const void *sphere) {
    atomic_fetch_add_explicit(&g_cull_sphere_calls, 1u, memory_order_relaxed);
    return cull_volume_test_sphere_core((const uint8_t *)vol, (const uint8_t *)sphere);
}

static void native_cull_volume_test_sphere_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_cull_sphere_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)cull_volume_test_sphere_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                        (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

#if !defined(__ARM_NEON)
static inline float eng_sse_minf(float a, float b) { return (a < b) ? a : b; }
static inline float eng_sse_maxf(float a, float b) { return (a > b) ? a : b; }
#endif

#if defined(__ARM_NEON)
static inline float32x4_t eng_sse_minps(float32x4_t a, float32x4_t b) {
    return vbslq_f32(vcltq_f32(a, b), a, b);
}

static inline float32x4_t eng_sse_maxps(float32x4_t a, float32x4_t b) {
    return vbslq_f32(vcgtq_f32(a, b), a, b);
}

static inline int eng_aabb_reject_xyz(float32x4_t lo_a, float32x4_t hi_a,
                                      float32x4_t lo_b, float32x4_t hi_b) {
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const uint32x4_t sep = vorrq_u32(vcltq_f32(hi_a, lo_b), vcltq_f32(hi_b, lo_a));
    return vmaxvq_u32(vandq_u32(sep, xyz_mask)) != 0u;
}
#endif

/* Exact equivalent of 0x0ec9000 (CG::CullVolume::testBox).
 * Returns 0 (outside), 1 (intersecting), or 2 (inside; also 2 when plane count <= 0).
 * Matches coarse AABB reject, identity-multiplied center, 8-corner re-bound with SSE
 * vminps/vmaxps semantics, second AABB reject, 2x haddps dot reductions, and 0.0f - r. */
static uint32_t cull_volume_test_box_core(const uint8_t *vol, const uint8_t *box) {
#if defined(__ARM_NEON)
    const float32x4_t bmin = engine_load_f32x4(box + 0x00u);
    const float32x4_t bmax = engine_load_f32x4(box + 0x10u);
    const float32x4_t vmin = engine_load_f32x4(vol + 0xd0u);
    const float32x4_t vmax = engine_load_f32x4(vol + 0xe0u);

    if (eng_aabb_reject_xyz(bmin, bmax, vmin, vmax)) return 0u;

    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t raw_c = vmulq_f32(vaddq_f32(bmax, bmin), half);
    const float32x4_t e = vsubq_f32(bmax, raw_c);

    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0x0u};
    const uint32x4_t w_mask = {0x0u, 0x0u, 0x0u, 0xffffffffu};
    const float32x4_t w_one = {0.0f, 0.0f, 0.0f, 1.0f};
    const float32x4_t zero = vdupq_n_f32(0.0f);
    /* Adding 0.0f preserves NaN/Inf/normal and normalizes -0.0f -> +0.0f, matching the
     * binary's identity-column multiply-add. */
    const float32x4_t c = vbslq_f32(xyz_mask, vaddq_f32(raw_c, zero), w_one);

    const float32x4_t ex = vsetq_lane_f32(vgetq_lane_f32(e, 0), zero, 0);
    const float32x4_t ey = vsetq_lane_f32(vgetq_lane_f32(e, 1), zero, 1);
    const float32x4_t ez = vsetq_lane_f32(vgetq_lane_f32(e, 2), zero, 2);

    float32x4_t rmin = {3.4028234663852886e+38f, 3.4028234663852886e+38f,
                        3.4028234663852886e+38f, 1.0f};
    float32x4_t rmax = {-3.4028234663852886e+38f, -3.4028234663852886e+38f,
                        -3.4028234663852886e+38f, 1.0f};

#define BB_CULL_UPDATE_CORNER(pt)                                              \
    do {                                                                       \
        const float32x4_t _p = (pt);                                           \
        rmax = vbslq_f32(w_mask, w_one, eng_sse_maxps(rmax, _p));              \
        rmin = vbslq_f32(w_mask, w_one, eng_sse_minps(rmin, _p));              \
    } while (0)

    const float32x4_t cp = vaddq_f32(ex, c);
    const float32x4_t cpp = vaddq_f32(ey, cp);
    BB_CULL_UPDATE_CORNER(vaddq_f32(ez, cpp));
    BB_CULL_UPDATE_CORNER(vsubq_f32(cpp, ez));
    const float32x4_t cpm = vsubq_f32(cp, ey);
    BB_CULL_UPDATE_CORNER(vaddq_f32(ez, cpm));
    BB_CULL_UPDATE_CORNER(vsubq_f32(cpm, ez));

    const float32x4_t cm = vsubq_f32(c, ex);
    const float32x4_t cmp = vaddq_f32(ey, cm);
    BB_CULL_UPDATE_CORNER(vaddq_f32(ez, cmp));
    BB_CULL_UPDATE_CORNER(vsubq_f32(cmp, ez));
    const float32x4_t cmm = vsubq_f32(cm, ey);
    BB_CULL_UPDATE_CORNER(vaddq_f32(ez, cmm));
    BB_CULL_UPDATE_CORNER(vsubq_f32(cmm, ez));
#undef BB_CULL_UPDATE_CORNER

    if (eng_aabb_reject_xyz(rmin, rmax, vmin, vmax)) return 0u;

    const int32_t count = engine_load_i32(vol + 0xf0u);
    if (count <= 0) return 2u;

    const float32x4_t abs_e = {
        fabsf(vgetq_lane_f32(e, 0)),
        fabsf(vgetq_lane_f32(e, 1)),
        fabsf(vgetq_lane_f32(e, 2)),
        0.0f,
    };
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const uint8_t *plane_ptr = vol + 0x10u;
    uint32_t intersect = 0u;
    for (int32_t i = 0; i < count; ++i) {
        const float32x4_t p = engine_load_f32x4(plane_ptr + (size_t)i * 0x10u);
        const float32x4_t abs_p = vreinterpretq_f32_u32(
            vandq_u32(vreinterpretq_u32_f32(p), abs_mask));
        const float32x4_t rvec = vmulq_f32(abs_e, abs_p);
        const float32x4_t rh1 = vpaddq_f32(rvec, rvec);
        const float32x4_t rh2 = vpaddq_f32(rh1, rh1);
        const float r = vgetq_lane_f32(rh2, 0);

        const float32x4_t dvec = vmulq_f32(c, p);
        const float32x4_t dh1 = vpaddq_f32(dvec, dvec);
        const float32x4_t dh2 = vpaddq_f32(dh1, dh1);
        const float d = vgetq_lane_f32(dh2, 0);

        if (r < d) return 0u;
        const float neg_r = 0.0f - r;
        if (neg_r < d) intersect = 1u;
    }
    return intersect ? 1u : 2u;
#else
    float bmin[4], bmax[4], vmin[4], vmax[4];
    memcpy(bmin, box + 0x00u, 16u);
    memcpy(bmax, box + 0x10u, 16u);
    memcpy(vmin, vol + 0xd0u, 16u);
    memcpy(vmax, vol + 0xe0u, 16u);
    for (int k = 0; k < 3; ++k) {
        if (bmax[k] < vmin[k] || vmax[k] < bmin[k]) return 0u;
    }

    float raw_c[4], e[4], c[4];
    for (int k = 0; k < 4; ++k) {
        raw_c[k] = (bmax[k] + bmin[k]) * 0.5f;
        e[k] = bmax[k] - raw_c[k];
    }
    c[0] = raw_c[0] + 0.0f;
    c[1] = raw_c[1] + 0.0f;
    c[2] = raw_c[2] + 0.0f;
    c[3] = 1.0f;

    float rmin[3] = {3.4028234663852886e+38f, 3.4028234663852886e+38f, 3.4028234663852886e+38f};
    float rmax[3] = {-3.4028234663852886e+38f, -3.4028234663852886e+38f, -3.4028234663852886e+38f};
    const float sx[8] = {1, 1, 1, 1, -1, -1, -1, -1};
    const float sy[8] = {1, 1, -1, -1, 1, 1, -1, -1};
    const float sz[8] = {1, -1, 1, -1, 1, -1, 1, -1};
    for (int j = 0; j < 8; ++j) {
        const float px = ((c[0] + sx[j] * e[0]) + 0.0f) + 0.0f;
        const float py = ((c[1] + 0.0f) + sy[j] * e[1]) + 0.0f;
        const float pz = ((c[2] + 0.0f) + 0.0f) + sz[j] * e[2];
        rmax[0] = eng_sse_maxf(rmax[0], px); rmin[0] = eng_sse_minf(rmin[0], px);
        rmax[1] = eng_sse_maxf(rmax[1], py); rmin[1] = eng_sse_minf(rmin[1], py);
        rmax[2] = eng_sse_maxf(rmax[2], pz); rmin[2] = eng_sse_minf(rmin[2], pz);
    }
    for (int k = 0; k < 3; ++k) {
        if (rmax[k] < vmin[k] || vmax[k] < rmin[k]) return 0u;
    }

    const int32_t count = engine_load_i32(vol + 0xf0u);
    if (count <= 0) return 2u;

    uint32_t intersect = 0u;
    for (int32_t i = 0; i < count; ++i) {
        float p[4];
        memcpy(p, vol + 0x10u + (size_t)i * 0x10u, 16u);
        const float rx = fabsf(e[0] * p[0]);
        const float ry = fabsf(e[1] * p[1]);
        const float rz = fabsf(e[2] * p[2]);
        const float r = (rx + ry) + (rz + 0.0f * fabsf(p[3]));
        const float d = (c[0] * p[0] + c[1] * p[1]) + (c[2] * p[2] + c[3] * p[3]);
        if (r < d) return 0u;
        const float neg_r = 0.0f - r;
        if (neg_r < d) intersect = 1u;
    }
    return intersect ? 1u : 2u;
#endif
}

static ABI uint32_t native_cull_volume_test_box(const void *vol, const void *box) {
    atomic_fetch_add_explicit(&g_cull_box_calls, 1u, memory_order_relaxed);
    return cull_volume_test_box_core((const uint8_t *)vol, (const uint8_t *)box);
}

static void native_cull_volume_test_box_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_cull_box_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)cull_volume_test_box_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                     (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Linear u32 key scan returning FIRST match index (or -1). 16-wide NEON fast path. */
static inline int32_t param_scan_key_u32(const uint32_t *keys, int32_t count, uint32_t key) {
    int32_t i = 0;
#if defined(__ARM_NEON)
    const uint32x4_t vkey = vdupq_n_u32(key);
    for (; i <= count - 16; i += 16) {
        const uint32x4_t m0 = vceqq_u32(vld1q_u32(keys + i + 0), vkey);
        const uint32x4_t m1 = vceqq_u32(vld1q_u32(keys + i + 4), vkey);
        const uint32x4_t m2 = vceqq_u32(vld1q_u32(keys + i + 8), vkey);
        const uint32x4_t m3 = vceqq_u32(vld1q_u32(keys + i + 12), vkey);
        const uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
        if (vmaxvq_u32(any) != 0u) {
            for (int32_t j = 0; j < 16; ++j) {
                if (keys[i + j] == key) return i + j;
            }
        }
    }
#endif
    for (; i < count; ++i) {
        if (keys[i] == key) return i;
    }
    return -1;
}

/* Exact equivalent of 0x2712bb0 (with inlined tail 0x2714040). */
static uint32_t param_lookup_u32_core(const uint8_t *self, uint32_t key, uint32_t *out_val) {
    const uint8_t *table = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x98u);
    if (!table) return 0u;
    const int32_t count = engine_load_i32(self + 0xa8u);
    int32_t idx = -1;
    if (count > 0) {
        const uint32_t *keys = (const uint32_t *)(uintptr_t)engine_load_u64(self + 0xa0u);
        idx = param_scan_key_u32(keys, count, key);
    }
    const uint32_t num_rows = engine_load_u32(table + 0x18u);
    if (num_rows <= (uint32_t)idx) return 0u;
    const uint8_t *row_meta = (const uint8_t *)(uintptr_t)engine_load_u64(table + 0x10u);
    const uint8_t *entries = (const uint8_t *)(uintptr_t)engine_load_u64(table + 0x20u);
    const int64_t entry_idx = (int64_t)engine_load_i32(row_meta + (int64_t)idx * 20);
    *out_val = engine_load_u32(entries + entry_idx * 0x38 + 0x30);
    return 1u;
}

static ABI uint32_t native_param_lookup_u32(const void *self, uint32_t key, uint32_t *out_val) {
    atomic_fetch_add_explicit(&g_param_lookup_u32_calls, 1u, memory_order_relaxed);
    return param_lookup_u32_core((const uint8_t *)self, key, out_val);
}

static void native_param_lookup_u32_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_param_lookup_u32_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)param_lookup_u32_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                 (uint32_t)regs->r[6],
                                                 (uint32_t *)(uintptr_t)regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x2712ac0 (with inlined tail 0x2713f70). */
static uint32_t param_lookup_ptr3_core(const uint8_t *self, uint32_t key,
                                       uint64_t *out0, uint64_t *out1, uint64_t *out2) {
    const uint8_t *table = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x98u);
    if (!table) return 0u;
    const int32_t count = engine_load_i32(self + 0xa8u);
    int32_t idx = -1;
    if (count > 0) {
        const uint32_t *keys = (const uint32_t *)(uintptr_t)engine_load_u64(self + 0xa0u);
        idx = param_scan_key_u32(keys, count, key);
    }
    const uint32_t num_rows = engine_load_u32(table + 0x18u);
    if (num_rows <= (uint32_t)idx) return 0u;
    const uint8_t *row_meta = (const uint8_t *)(uintptr_t)engine_load_u64(table + 0x10u);
    const uint8_t *entries = (const uint8_t *)(uintptr_t)engine_load_u64(table + 0x20u);
    const uint8_t *meta = row_meta + (int64_t)idx * 20;
    const int64_t entry_idx = (int64_t)engine_load_i32(meta + 0x00u);
    const uint64_t base_ptr = engine_load_u64(entries + entry_idx * 0x38);
    if (!base_ptr) return 0u;
    const uint32_t stride = engine_load_u32(table + 0x30u);
    if (!stride) return 0u;
    const uint32_t off0 = engine_load_u32(meta + 0x08u);
    const uint32_t off1 = engine_load_u32(meta + 0x0cu);
    const uint32_t off2 = engine_load_u32(meta + 0x10u);
    *out0 = base_ptr + (uint64_t)(uint32_t)(off0 * stride);
    *out1 = base_ptr + (uint64_t)(uint32_t)(off1 * stride);
    *out2 = base_ptr + (uint64_t)(uint32_t)(off2 * stride);
    return 1u;
}

static ABI uint32_t native_param_lookup_ptr3(const void *self, uint32_t key,
                                             uint64_t *out0, uint64_t *out1, uint64_t *out2) {
    atomic_fetch_add_explicit(&g_param_lookup_ptr3_calls, 1u, memory_order_relaxed);
    return param_lookup_ptr3_core((const uint8_t *)self, key, out0, out1, out2);
}

static void native_param_lookup_ptr3_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_param_lookup_ptr3_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)param_lookup_ptr3_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                  (uint32_t)regs->r[6],
                                                  (uint64_t *)(uintptr_t)regs->r[2],
                                                  (uint64_t *)(uintptr_t)regs->r[1],
                                                  (uint64_t *)(uintptr_t)regs->r[8]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact UTF-16 normalization matching FD4::ResName / ResRepository (0x0fe68f0, 0x29b46f0):
 * 'A'..'Z' -> 'a'..'z', '\\' -> '/'. */
static inline uint16_t res_norm_u16(uint16_t c) {
    if ((uint16_t)(c - 0x41u) <= 0x19u) return (uint16_t)(c + 0x20u);
    if (c == 0x5cu) return 0x2fu;
    return c;
}

static uint32_t res_hash_u16(const uint16_t *s) {
    uint32_t h = 0u;
    if (!s) return 0u;
    for (;;) {
        const uint16_t c = engine_load_u16((const uint8_t *)s);
        if (c == 0u) break;
        h = h * 0x89u + (uint32_t)res_norm_u16(c);
        ++s;
    }
    return h;
}

static inline uint32_t res_key_hash(uint8_t *key) {
    if (key[0x0cu] != 0u) {
        const uint16_t *s = (const uint16_t *)(uintptr_t)engine_load_u64(key + 0x00u);
        const uint32_t h = res_hash_u16(s);
        engine_store_u32(key + 0x08u, h);
        key[0x0cu] = 0u;
        return h;
    }
    return engine_load_u32(key + 0x08u);
}

static inline const uint16_t *res_entry_wstr(const uint8_t *entry) {
    if (engine_load_u64(entry + 0x28u) < 8u) {
        return (const uint16_t *)(entry + 0x10u);
    }
    return (const uint16_t *)(uintptr_t)engine_load_u64(entry + 0x10u);
}

/* Exact equivalent of 0x29b46f0 (FD4::ResName::equals). */
static uint32_t fd4_resname_equals_core(uint8_t *key, uint8_t *entry) {
    const uint32_t h_key = res_key_hash(key);
    uint32_t h_ent = 0u;
    if (entry[0x44u] != 0u) {
        h_ent = res_hash_u16(res_entry_wstr(entry));
        engine_store_u32(entry + 0x40u, h_ent);
        entry[0x44u] = 0u;
    } else {
        h_ent = engine_load_u32(entry + 0x40u);
    }
    if (h_key != h_ent) return 0u;

    const uint16_t *a = (const uint16_t *)(uintptr_t)engine_load_u64(key + 0x00u);
    const uint16_t *b = res_entry_wstr(entry);
    if (!a || !b) return (a == b) ? 1u : 0u;
    for (;;) {
        const uint16_t ca = res_norm_u16(engine_load_u16((const uint8_t *)a));
        const uint16_t cb = res_norm_u16(engine_load_u16((const uint8_t *)b));
        ++a;
        ++b;
        if (ca == 0u || ca != cb) {
            return (ca == cb) ? 1u : 0u;
        }
    }
}

static ABI uint8_t native_fd4_resname_equals(void *key, void *entry) {
    atomic_fetch_add_explicit(&g_resname_equals_calls, 1u, memory_order_relaxed);
    return (uint8_t)fd4_resname_equals_core((uint8_t *)key, (uint8_t *)entry);
}

static void native_fd4_resname_equals_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_resname_equals_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)fd4_resname_equals_core((uint8_t *)(uintptr_t)regs->r[7],
                                                   (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x0fe68f0 (FD4::ResRepository::find). */
static uint64_t fd4_resrepo_find_core(const uint8_t *repo, uint8_t *key) {
    const uint32_t h = res_key_hash(key);
    const uint32_t num_buckets = engine_load_u32(repo + 0x1cu);
    const uint32_t idx = h % num_buckets;
    const uint8_t *buckets = (const uint8_t *)(uintptr_t)engine_load_u64(repo + 0x20u);
    uint8_t *node = (uint8_t *)(uintptr_t)engine_load_u64(buckets + (size_t)idx * 8u);
    while (node) {
        if (fd4_resname_equals_core(key, node + 0x08u)) {
            return (uint64_t)(uintptr_t)node;
        }
        node = (uint8_t *)(uintptr_t)engine_load_u64(node + 0x58u);
    }
    return 0u;
}

static ABI uint64_t native_fd4_resrepo_find(const void *repo, void *key) {
    atomic_fetch_add_explicit(&g_resrepo_find_calls, 1u, memory_order_relaxed);
    return fd4_resrepo_find_core((const uint8_t *)repo, (uint8_t *)key);
}

static void native_fd4_resrepo_find_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_resrepo_find_calls, 1u, memory_order_relaxed);
    regs->r[0] = fd4_resrepo_find_core((const uint8_t *)(uintptr_t)regs->r[7],
                                       (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x1399bf0 (Sprj::EventFlagManager::getFlag). */
static uint32_t event_flag_get_core(BbCpu *cpu, int32_t flag_id) {
    const uint64_t base = g_engine_image_base;
    const uint8_t *slot = (const uint8_t *)(uintptr_t)(base + ENG_EVENT_FLAG_SLOT_OFFSET);
    uint64_t mgr_addr = engine_load_u64(slot);
    if (mgr_addr == 0u) {
        const uint64_t args[4] = {
            base + ENG_STR_EF_FILE_OFFSET,
            0xb1u,
            base + ENG_STR_EF_FMT_OFFSET,
            base + ENG_STR_EF_NAME_OFFSET,
        };
        bbcpu_call_abi_cpu(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET, 4, args);
        mgr_addr = engine_load_u64(slot);
    }
    if (flag_id < 0) return 0u;

    const uint8_t *mgr = (const uint8_t *)(uintptr_t)mgr_addr;
    const uint32_t div = engine_load_u32(mgr + 0x1cu);
    const uint32_t uflag = (uint32_t)flag_id;
    const uint32_t q = uflag / div;
    const uint32_t rem = uflag - (uint32_t)(q * div);

    const uint64_t head = engine_load_u64(mgr + 0x38u);
    uint64_t y = head;
    uint64_t x = engine_load_u64((const uint8_t *)(uintptr_t)(head + 0x08u));
    while (*(const uint8_t *)(uintptr_t)(x + 0x19u) == 0u) {
        if (engine_load_u32((const uint8_t *)(uintptr_t)(x + 0x20u)) < q) {
            x = engine_load_u64((const uint8_t *)(uintptr_t)(x + 0x10u));
        } else {
            y = x;
            x = engine_load_u64((const uint8_t *)(uintptr_t)x);
        }
    }
    if (y == head || engine_load_u32((const uint8_t *)(uintptr_t)(y + 0x20u)) > q) return 0u;

    const uint8_t *node = (const uint8_t *)(uintptr_t)y;
    const uint32_t mode = engine_load_u32(node + 0x28u);
    uint64_t bits_addr = 0u;
    if (mode == 2u) {
        bits_addr = engine_load_u64(node + 0x30u);
    } else if (mode == 1u) {
        const uint32_t stride = engine_load_u32(mgr + 0x20u);
        const uint32_t idx = engine_load_u32(node + 0x30u);
        /* Exact 32-bit unsigned multiply wrap zero-extended to 64 bits. */
        const uint32_t off = (uint32_t)(stride * idx);
        bits_addr = engine_load_u64(mgr + 0x28u) + (uint64_t)off;
    } else {
        return 0u;
    }
    if (bits_addr == 0u) return 0u;

    const uint8_t byte_val = ((const uint8_t *)(uintptr_t)bits_addr)[rem >> 3];
    const uint32_t bit = (~rem) & 7u;
    return ((uint32_t)byte_val >> bit) & 1u;
}

static ABI uint8_t native_event_flag_get(void *unused, int32_t flag_id) {
    (void)unused;
    atomic_fetch_add_explicit(&g_event_flag_get_calls, 1u, memory_order_relaxed);
    return (uint8_t)event_flag_get_core(NULL, flag_id);
}

static void native_event_flag_get_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_event_flag_get_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)event_flag_get_core(cpu, (int32_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x227b120 (13-bucket hash-set scan with virtual tail-call on hit). */
static int hashset13_find(const uint8_t *set, uint64_t obj) {
    const uint64_t b = obj % 13ull;
    const uint8_t *buckets = (const uint8_t *)(uintptr_t)engine_load_u64(set + 0x90u);
    const uint8_t *bp = buckets + b * 40u;
    const uint64_t begin_addr = engine_load_u64(bp + 0x08u);
    const uint64_t end_addr = engine_load_u64(bp + 0x10u);
    const uint64_t *p = (const uint64_t *)(uintptr_t)begin_addr;
    const uint64_t *end = (const uint64_t *)(uintptr_t)end_addr;
#if defined(__ARM_NEON)
    const uint64x2_t target = vdupq_n_u64(obj);
    while (p + 2 <= end) {
        uint64x2_t v;
        memcpy(&v, p, sizeof(v));
        const uint64x2_t eq = vceqq_u64(v, target);
        if ((vgetq_lane_u64(eq, 0) | vgetq_lane_u64(eq, 1)) != 0u) return 1;
        p += 2;
    }
#endif
    while (p < end) {
        uint64_t cur = 0u;
        memcpy(&cur, p, sizeof(cur));
        if (cur == obj) return 1;
        ++p;
    }
    return 0;
}

static ABI void native_hashset13_scan(const void *set, uint64_t obj) {
    atomic_fetch_add_explicit(&g_hashset13_scan_calls, 1u, memory_order_relaxed);
    if (!hashset13_find((const uint8_t *)set, obj)) return;
    const uint64_t new_rdi = engine_load_u64((const uint8_t *)(uintptr_t)(obj + 0x30u));
    const uint64_t new_rsi = obj + 0x28u;
    const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)new_rdi);
    const uint64_t target = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x28u));
    const uint64_t args[2] = {new_rdi, new_rsi};
    bbcpu_call_abi((uintptr_t)target, 2, args);
}

static void native_hashset13_scan_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_hashset13_scan_calls, 1u, memory_order_relaxed);
    const uint64_t obj = regs->r[6];
    if (hashset13_find((const uint8_t *)(uintptr_t)regs->r[7], obj)) {
        const uint64_t new_rdi = engine_load_u64((const uint8_t *)(uintptr_t)(obj + 0x30u));
        const uint64_t new_rsi = obj + 0x28u;
        const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)new_rdi);
        const uint64_t target = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x28u));
        const uint64_t args[2] = {new_rdi, new_rsi};
        bbcpu_call_abi_cpu(cpu, (uintptr_t)target, 2, args);
    }
    regs->rip = engine_pop_ret_rc(regs);
}

/* Shared exact equivalent of 0x21692e0 (setPixelTextures) and 0x2168f60 (setDomainTextures). */
static void set_stage_textures_core(uint8_t *ctx, uint32_t start_slot, uint32_t count,
                                    size_t off_lo, size_t off_hi) {
    const uint64_t s = (uint64_t)start_slot;
    const uint64_t c = (uint64_t)count;
    const uint64_t end = c + s;
    const uint64_t s_m64 = s - 64ull;
    const uint64_t sar_s = (uint64_t)((int64_t)s_m64 >> 6);
    const uint64_t sar_e = (uint64_t)((int64_t)(end - 65ull) >> 6);

    const uint64_t lo_start = (uint64_t)(uint32_t)((uint32_t)sar_s | 0x40u) & s;
    const uint64_t hi_start = (~sar_s) & s_m64;
    const uint64_t lo_end = (uint64_t)(uint32_t)((uint32_t)sar_e | 0x40u) & end;
    const uint64_t hi_end = (~sar_e) & (end - 64ull);

    const uint64_t lo_len = lo_end - lo_start;
    const uint64_t hi_len = hi_end - hi_start;
    const uint64_t lo_mask = (((1ull << (lo_len & 63u)) + ~(lo_len >> 6)) << (lo_start & 63u));
    const uint64_t hi_mask = (((1ull << (hi_len & 63u)) + ~(hi_len >> 6)) << (hi_start & 63u));

    engine_store_u64(ctx + off_lo, engine_load_u64(ctx + off_lo) | lo_mask);
    engine_store_u64(ctx + off_hi, engine_load_u64(ctx + off_hi) | hi_mask);
}

static ABI void native_set_pixel_textures(void *ctx, uint32_t unused, uint32_t start_slot,
                                          uint32_t count) {
    (void)unused;
    atomic_fetch_add_explicit(&g_set_pixel_tex_calls, 1u, memory_order_relaxed);
    set_stage_textures_core((uint8_t *)ctx, start_slot, count, 0x1968u, 0x1970u);
}

static void native_set_pixel_textures_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_set_pixel_tex_calls, 1u, memory_order_relaxed);
    set_stage_textures_core((uint8_t *)(uintptr_t)regs->r[7],
                            (uint32_t)regs->r[2],
                            (uint32_t)regs->r[1],
                            0x1968u, 0x1970u);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_set_domain_textures(void *ctx, uint32_t unused, uint32_t start_slot,
                                           uint32_t count) {
    (void)unused;
    atomic_fetch_add_explicit(&g_set_domain_tex_calls, 1u, memory_order_relaxed);
    set_stage_textures_core((uint8_t *)ctx, start_slot, count, 0x0ce8u, 0x0cf0u);
}

static void native_set_domain_textures_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_set_domain_tex_calls, 1u, memory_order_relaxed);
    set_stage_textures_core((uint8_t *)(uintptr_t)regs->r[7],
                            (uint32_t)regs->r[2],
                            (uint32_t)regs->r[1],
                            0x0ce8u, 0x0cf0u);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Shared helper for 0x2169370 (pixel), 0x2168ff0 (domain), 0x2168d90 (vertex).
 * Splits lock orq at 4-byte-aligned cb+0x44 into 32-bit __atomic_fetch_or at cb+0x44 / cb+0x48
 * so ARM64 ldsetal never faults on 4-byte alignment. */
static void set_const_bufs_core(uint8_t *ctx, uint32_t start_slot, uint32_t count,
                                const uint64_t *cbs, size_t dirty_off, uint64_t stage_flag) {
    uint64_t dirty_mask = 0ull;
    if (count != 0u) {
        const uint32_t shift = start_slot + 16u;
        if (shift < 64u) {
            const uint64_t raw = count >= 64u ? ~0ull : ((1ull << count) - 1ull);
            dirty_mask = raw << shift;
        }
    }
    if (dirty_mask != 0ull) {
        uint8_t *dirty_addr = ctx + dirty_off;
        if (((uintptr_t)dirty_addr & 7u) == 0u) {
            __atomic_fetch_or((uint64_t *)dirty_addr, dirty_mask, __ATOMIC_RELEASE);
        } else {
            engine_store_u64(dirty_addr, engine_load_u64(dirty_addr) | dirty_mask);
        }
    }
    if (count == 0u) return;

    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t cb_addr = engine_load_u64((const uint8_t *)(cbs + i));
        if (cb_addr == 0u) continue;
        const uint32_t slot = start_slot + i;
        const uint64_t bit = slot < 64u ? (1ull << slot) : 0ull;
        uint8_t *cb = (uint8_t *)(uintptr_t)cb_addr;
        const uint64_t want = bit | stage_flag;
        const uint32_t want_lo = (uint32_t)want;
        const uint32_t want_hi = (uint32_t)(want >> 32);
        const uint32_t cur_lo = engine_load_u32(cb + 0x44u);
        const uint32_t cur_hi = want_hi != 0u ? engine_load_u32(cb + 0x48u) : 0u;
        if ((cur_lo & want_lo) != want_lo || (cur_hi & want_hi) != want_hi) {
            /* Update high word before low word so stage_flag in cb+0x44 is never published early. */
            if (want_hi != 0u) {
                __atomic_fetch_or((uint32_t *)(cb + 0x48u), want_hi, __ATOMIC_SEQ_CST);
            }
            if (want_lo != 0u) {
                __atomic_fetch_or((uint32_t *)(cb + 0x44u), want_lo, __ATOMIC_SEQ_CST);
            }
        }
    }
}

static ABI void native_set_pixel_cb(void *ctx, uint32_t unused, uint32_t start_slot,
                                    uint32_t count, const uint64_t *cbs) {
    (void)unused;
    atomic_fetch_add_explicit(&g_set_pixel_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)ctx, start_slot, count, cbs, 0x1978u, 0x100000ull);
}

static void native_set_pixel_cb_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_set_pixel_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)(uintptr_t)regs->r[7],
                        (uint32_t)regs->r[2],
                        (uint32_t)regs->r[1],
                        (const uint64_t *)(uintptr_t)regs->r[8],
                        0x1978u, 0x100000ull);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_set_domain_cb(void *ctx, uint32_t unused, uint32_t start_slot,
                                     uint32_t count, const uint64_t *cbs) {
    (void)unused;
    atomic_fetch_add_explicit(&g_set_domain_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)ctx, start_slot, count, cbs, 0x0cf8u, 0x40000ull);
}

static void native_set_domain_cb_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_set_domain_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)(uintptr_t)regs->r[7],
                        (uint32_t)regs->r[2],
                        (uint32_t)regs->r[1],
                        (const uint64_t *)(uintptr_t)regs->r[8],
                        0x0cf8u, 0x40000ull);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_set_vertex_cb(void *ctx, uint32_t unused, uint32_t start_slot,
                                     uint32_t count, const uint64_t *cbs) {
    (void)unused;
    atomic_fetch_add_explicit(&g_set_vertex_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)ctx, start_slot, count, cbs, 0x0078u, 0x10000ull);
}

static void native_set_vertex_cb_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_set_vertex_cb_calls, 1u, memory_order_relaxed);
    set_const_bufs_core((uint8_t *)(uintptr_t)regs->r[7],
                        (uint32_t)regs->r[2],
                        (uint32_t)regs->r[1],
                        (const uint64_t *)(uintptr_t)regs->r[8],
                        0x0078u, 0x10000ull);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Exact equivalent of 0x20afb90 (DL::Geom::intersectAABB_OBB, 15-axis SAT).
 * Preserves exact vhaddps pairwise addition order ((a0+a1)+(a2+a3)) and ordered
 * vcmplt_osps NaN semantics (NaN never triggers separation). */
static inline float eng_hadd4(float x, float y, float z, float w) {
    const float s01 = x + y;
    const float s23 = z + w;
    return s01 + s23;
}

#if !defined(__ARM_NEON)
static inline float eng_abs_f32(float x) {
    uint32_t b = 0u;
    memcpy(&b, &x, sizeof(b));
    b &= 0x7fffffffu;
    memcpy(&x, &b, sizeof(x));
    return x;
}
#endif

static inline int eng_sat_sep3(float r0, float r1, float r2, float l0, float l1, float l2) {
    return (r0 < l0) || (r1 < l1) || (r2 < l2);
}

static uint32_t aabb_obb_intersect_core(const uint8_t *aabb, const uint8_t *obb) {
#if defined(__ARM_NEON)
    const uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    const uint32x4_t abs_xyz_mask = {0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0u};
    const uint32x4_t xyz_mask = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0u};
    const float32x4_t v_half = vdupq_n_f32(0.5f);

    const float32x4_t bmin = engine_load_f32x4(aabb + 0x00u);
    const float32x4_t bmax = engine_load_f32x4(aabb + 0x10u);
    const float32x4_t bc = vmulq_f32(vaddq_f32(bmin, bmax), v_half);
    const float32x4_t h = vmulq_f32(vsubq_f32(bmax, bmin), v_half);

    const float32x4_t ext = engine_load_f32x4(obb + 0x00u);
    const float32x4_t a0 = engine_load_f32x4(obb + 0x10u);
    const float32x4_t a1 = engine_load_f32x4(obb + 0x20u);
    const float32x4_t a2 = engine_load_f32x4(obb + 0x30u);
    const float32x4_t oc = engine_load_f32x4(obb + 0x40u);
    const float32x4_t t = vsubq_f32(oc, bc);

    /* Transpose axes into columns with w = 0 (matching vunpck + vmovlh/hlps). */
    const float32x4_t col0 = {vgetq_lane_f32(a0, 0), vgetq_lane_f32(a1, 0), vgetq_lane_f32(a2, 0), 0.0f};
    const float32x4_t col1 = {vgetq_lane_f32(a0, 1), vgetq_lane_f32(a1, 1), vgetq_lane_f32(a2, 1), 0.0f};
    const float32x4_t col2 = {vgetq_lane_f32(a0, 2), vgetq_lane_f32(a1, 2), vgetq_lane_f32(a2, 2), 0.0f};
    const float32x4_t abs_c0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(col0), abs_mask));
    const float32x4_t abs_c1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(col1), abs_mask));
    const float32x4_t abs_c2 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(col2), abs_mask));

    /* Group 1: 3 AABB world axes. */
    const float32x4_t ext_xyz = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(ext), xyz_mask));
    const float32x4_t p0 = vmulq_f32(ext_xyz, abs_c0);
    const float32x4_t p1 = vmulq_f32(ext_xyz, abs_c1);
    const float32x4_t p2 = vmulq_f32(ext_xyz, abs_c2);
    const float32x4_t r_w = vaddq_f32(
        (float32x4_t){eng_hadd4(vgetq_lane_f32(p0, 0), vgetq_lane_f32(p0, 1), vgetq_lane_f32(p0, 2), vgetq_lane_f32(p0, 3)),
                      eng_hadd4(vgetq_lane_f32(p1, 0), vgetq_lane_f32(p1, 1), vgetq_lane_f32(p1, 2), vgetq_lane_f32(p1, 3)),
                      eng_hadd4(vgetq_lane_f32(p2, 0), vgetq_lane_f32(p2, 1), vgetq_lane_f32(p2, 2), vgetq_lane_f32(p2, 3)),
                      0.0f},
        h);
    const float32x4_t t_abs = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(t), abs_xyz_mask));
    if (eng_sat_sep3(vgetq_lane_f32(r_w, 0), vgetq_lane_f32(r_w, 1), vgetq_lane_f32(r_w, 2),
                     vgetq_lane_f32(t_abs, 0), vgetq_lane_f32(t_abs, 1), vgetq_lane_f32(t_abs, 2))) {
        return 0u;
    }

    /* Group 2: 3 OBB local axes. */
    const float32x4_t t_xyz = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(t), xyz_mask));
    const float32x4_t q0 = vmulq_f32(a0, t_xyz);
    const float32x4_t q1 = vmulq_f32(t_xyz, a1);
    const float32x4_t q2 = vmulq_f32(t_xyz, a2);
    const float32x4_t lhs2 = vreinterpretq_f32_u32(vandq_u32(
        vreinterpretq_u32_f32((float32x4_t){
            eng_hadd4(vgetq_lane_f32(q0, 0), vgetq_lane_f32(q0, 1), vgetq_lane_f32(q0, 2), vgetq_lane_f32(q0, 3)),
            eng_hadd4(vgetq_lane_f32(q1, 0), vgetq_lane_f32(q1, 1), vgetq_lane_f32(q1, 2), vgetq_lane_f32(q1, 3)),
            eng_hadd4(vgetq_lane_f32(q2, 0), vgetq_lane_f32(q2, 1), vgetq_lane_f32(q2, 2), vgetq_lane_f32(q2, 3)),
            0.0f}),
        abs_xyz_mask));
    const float32x4_t rb01 = vaddq_f32(vmulq_laneq_f32(abs_c0, h, 0), vmulq_laneq_f32(abs_c1, h, 1));
    const float32x4_t rb = vaddq_f32(vmulq_laneq_f32(abs_c2, h, 2), rb01);
    const float32x4_t rhs2 = vaddq_f32(ext, rb);
    if (eng_sat_sep3(vgetq_lane_f32(rhs2, 0), vgetq_lane_f32(rhs2, 1), vgetq_lane_f32(rhs2, 2),
                     vgetq_lane_f32(lhs2, 0), vgetq_lane_f32(lhs2, 1), vgetq_lane_f32(lhs2, 2))) {
        return 0u;
    }

    /* Groups 3..5: 9 cross-product axes (e_i x a_j). */
    const float32x4_t a0_abs = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a0), abs_mask));
    const float32x4_t a1_abs = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a1), abs_mask));
    const float32x4_t a2_abs = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a2), abs_mask));
    const float32x4_t t_yzxw = __builtin_shufflevector(t, t, 1, 2, 0, 3);
    const float32x4_t h_yzxw = __builtin_shufflevector(h, h, 1, 2, 0, 3);
    const float32x4_t h_zxyw = __builtin_shufflevector(h, h, 2, 0, 1, 3);

    /* j = 0 (a0) */
    {
        const float32x4_t a_yzxw = __builtin_shufflevector(a0, a0, 1, 2, 0, 3);
        const float32x4_t cr = vsubq_f32(vmulq_f32(t, a_yzxw), vmulq_f32(t_yzxw, a0));
        const float32x4_t lhs = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(__builtin_shufflevector(cr, cr, 1, 2, 0, 0)), abs_xyz_mask));
        const float32x4_t aa_yzxw = __builtin_shufflevector(a0_abs, a0_abs, 1, 2, 0, 3);
        const float32x4_t aa_zxyw = __builtin_shufflevector(a0_abs, a0_abs, 2, 0, 1, 3);
        const float32x4_t ra = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(vaddq_f32(vmulq_f32(h_zxyw, aa_yzxw), vmulq_f32(h_yzxw, aa_zxyw))),
            xyz_mask));
        const float32x4_t rb_j = vaddq_f32(vmulq_laneq_f32(a2_abs, ext, 1), vmulq_laneq_f32(a1_abs, ext, 2));
        const float32x4_t rhs = vaddq_f32(ra, rb_j);
        if (eng_sat_sep3(vgetq_lane_f32(rhs, 0), vgetq_lane_f32(rhs, 1), vgetq_lane_f32(rhs, 2),
                         vgetq_lane_f32(lhs, 0), vgetq_lane_f32(lhs, 1), vgetq_lane_f32(lhs, 2))) {
            return 0u;
        }
    }
    /* j = 1 (a1) */
    {
        const float32x4_t a_yzxw = __builtin_shufflevector(a1, a1, 1, 2, 0, 3);
        const float32x4_t cr = vsubq_f32(vmulq_f32(t, a_yzxw), vmulq_f32(t_yzxw, a1));
        const float32x4_t lhs = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(__builtin_shufflevector(cr, cr, 1, 2, 0, 0)), abs_xyz_mask));
        const float32x4_t aa_yzxw = __builtin_shufflevector(a1_abs, a1_abs, 1, 2, 0, 3);
        const float32x4_t aa_zxyw = __builtin_shufflevector(a1_abs, a1_abs, 2, 0, 1, 3);
        const float32x4_t ra = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(vaddq_f32(vmulq_f32(h_zxyw, aa_yzxw), vmulq_f32(h_yzxw, aa_zxyw))),
            xyz_mask));
        const float32x4_t rb_j = vaddq_f32(vmulq_laneq_f32(a2_abs, ext, 0), vmulq_laneq_f32(a0_abs, ext, 2));
        const float32x4_t rhs = vaddq_f32(ra, rb_j);
        if (eng_sat_sep3(vgetq_lane_f32(rhs, 0), vgetq_lane_f32(rhs, 1), vgetq_lane_f32(rhs, 2),
                         vgetq_lane_f32(lhs, 0), vgetq_lane_f32(lhs, 1), vgetq_lane_f32(lhs, 2))) {
            return 0u;
        }
    }
    /* j = 2 (a2) */
    {
        const float32x4_t a_yzxw = __builtin_shufflevector(a2, a2, 1, 2, 0, 3);
        const float32x4_t cr = vsubq_f32(vmulq_f32(t, a_yzxw), vmulq_f32(t_yzxw, a2));
        const float32x4_t lhs = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(__builtin_shufflevector(cr, cr, 1, 2, 0, 0)), abs_xyz_mask));
        const float32x4_t aa_yzxw = __builtin_shufflevector(a2_abs, a2_abs, 1, 2, 0, 3);
        const float32x4_t aa_zxyw = __builtin_shufflevector(a2_abs, a2_abs, 2, 0, 1, 3);
        const float32x4_t ra = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(vaddq_f32(vmulq_f32(h_zxyw, aa_yzxw), vmulq_f32(h_yzxw, aa_zxyw))),
            xyz_mask));
        const float32x4_t rb_j = vaddq_f32(vmulq_laneq_f32(a1_abs, ext, 0), vmulq_laneq_f32(a0_abs, ext, 1));
        const float32x4_t rhs = vaddq_f32(ra, rb_j);
        return eng_sat_sep3(vgetq_lane_f32(rhs, 0), vgetq_lane_f32(rhs, 1), vgetq_lane_f32(rhs, 2),
                            vgetq_lane_f32(lhs, 0), vgetq_lane_f32(lhs, 1), vgetq_lane_f32(lhs, 2))
            ? 0u : 1u;
    }
#else
    float bmin[3], bmax[3], h[3], t[3], ext[3], a[3][3], aa[3][3];
    for (int k = 0; k < 3; ++k) {
        bmin[k] = engine_load_f32(aabb + k * 4);
        bmax[k] = engine_load_f32(aabb + 0x10u + k * 4);
        const float bc = (bmin[k] + bmax[k]) * 0.5f;
        h[k] = (bmax[k] - bmin[k]) * 0.5f;
        t[k] = engine_load_f32(obb + 0x40u + k * 4) - bc;
        ext[k] = engine_load_f32(obb + k * 4);
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            a[r][c] = engine_load_f32(obb + 0x10u + r * 0x10u + c * 4);
            aa[r][c] = eng_abs_f32(a[r][c]);
        }
    }
    for (int c = 0; c < 3; ++c) {
        const float r = eng_hadd4(ext[0] * aa[0][c], ext[1] * aa[1][c], ext[2] * aa[2][c], 0.0f) + h[c];
        if (r < eng_abs_f32(t[c])) return 0u;
    }
    for (int r = 0; r < 3; ++r) {
        const float l = eng_abs_f32(eng_hadd4(a[r][0] * t[0], a[r][1] * t[1], a[r][2] * t[2], 0.0f));
        const float rb = (aa[r][2] * h[2]) + ((aa[r][0] * h[0]) + (aa[r][1] * h[1]));
        if (ext[r] + rb < l) return 0u;
    }
    const int o1[3] = {1, 0, 0};
    const int o2[3] = {2, 2, 1};
    for (int j = 0; j < 3; ++j) {
        const float cy = t[0] * a[j][1] - t[1] * a[j][0];
        const float cz = t[1] * a[j][2] - t[2] * a[j][1];
        const float cx = t[2] * a[j][0] - t[0] * a[j][2];
        const float lv[3] = {eng_abs_f32(cz), eng_abs_f32(cx), eng_abs_f32(cy)};
        const int idx_a[3] = {1, 2, 0};
        const int idx_b[3] = {2, 0, 1};
        for (int i = 0; i < 3; ++i) {
            const float ra = (h[idx_b[i]] * aa[j][idx_a[i]]) + (h[idx_a[i]] * aa[j][idx_b[i]]);
            const float rb = (ext[o1[j]] * aa[o2[j]][i]) + (ext[o2[j]] * aa[o1[j]][i]);
            if (ra + rb < lv[i]) return 0u;
        }
    }
    return 1u;
#endif
}

static ABI uint8_t native_aabb_obb_intersect(const void *aabb, const void *obb) {
    atomic_fetch_add_explicit(&g_aabb_obb_calls, 1u, memory_order_relaxed);
    return (uint8_t)aabb_obb_intersect_core((const uint8_t *)aabb, (const uint8_t *)obb);
}

static void native_aabb_obb_intersect_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_aabb_obb_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)aabb_obb_intersect_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                   (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * DLRegularHeap::{alloc, free, allocAligned} (0x2085730, 0x20858a0, 0x2085a60)
 *
 * Heap layout:
 *   +0x00: uint64_t bitmap
 *   +0x08: uint64_t start
 *   +0x10: uint64_t end
 *   +0x18: uint64_t free_bytes
 *   +0x20: uint64_t alloc_count
 *   +0x18 + (bucket << 4): free-list sentinel (prev at +0x10, next at +0x18)
 *
 * Block header (16B used, 32B free; user ptr = blk + 0x10):
 *   +0x00: uint64_t prev_block (valid when prev block is free, i.e., (tag & 2) == 0)
 *   +0x08: uint64_t next_tagged (bits [63:2] = next header ptr, bit 0 = used, bit 1 = prev_used)
 * ============================================================================ */

static inline uint32_t dlheap_bucket(uint64_t size) {
    return 63u - (uint32_t)__builtin_clzll(size);
}

static inline void dlheap_unlink(uint8_t *heap, uint64_t blk, uint32_t bucket) {
    const uint64_t prev = engine_load_u64((const uint8_t *)(uintptr_t)(blk + 0x10u));
    const uint64_t next = engine_load_u64((const uint8_t *)(uintptr_t)(blk + 0x18u));
    engine_store_u64((uint8_t *)(uintptr_t)(prev + 0x18u), next);
    engine_store_u64((uint8_t *)(uintptr_t)(next + 0x10u), prev);
    if (next == prev) {
        const uint64_t bm = engine_load_u64(heap);
        engine_store_u64(heap, bm & ~(1ull << bucket));
    }
}

static inline void dlheap_insert(uint8_t *heap, uint64_t blk, uint64_t size) {
    const uint32_t bucket = dlheap_bucket(size);
    const uint64_t sent = (uint64_t)(uintptr_t)(heap + ((size_t)bucket << 4) + 0x18u);
    const uint64_t head = engine_load_u64((const uint8_t *)(uintptr_t)(sent + 0x18u));
    engine_store_u64((uint8_t *)(uintptr_t)(sent + 0x18u), blk);
    engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x10u), sent);
    engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x18u), head);
    engine_store_u64((uint8_t *)(uintptr_t)(head + 0x10u), blk);
    if (head == sent) {
        const uint64_t bm = engine_load_u64(heap);
        engine_store_u64(heap, bm | (1ull << bucket));
    }
}

static uint64_t dlheap_round_size(uint64_t size) {
    if (size < 25ull) return 24ull;
    return ((size - 9ull) & ~15ull) + 24ull;
}

static uint64_t dlheap_alloc_core(uint8_t *heap, uint64_t size) {
    const uint64_t free_bytes = engine_load_u64(heap + 0x18u);
    if (free_bytes < size) return 0u;

    const uint64_t req = dlheap_round_size(size);
    const uint64_t total = req + 8ull;
    uint32_t b = dlheap_bucket(total);
    const uint64_t bm = engine_load_u64(heap);
    const uint64_t higher = bm & (0xfffffffffffffffeull << b);
    uint64_t blk = 0u;

    if (higher != 0u) {
        b = (uint32_t)__builtin_ctzll(higher);
        blk = engine_load_u64(heap + ((size_t)b << 4) + 0x30u);
    } else {
        if (((bm >> b) & 1ull) == 0u) return 0u;
        const uint64_t sent = (uint64_t)(uintptr_t)(heap + ((size_t)b << 4) + 0x18u);
        uint64_t cur = engine_load_u64((const uint8_t *)(uintptr_t)(sent + 0x18u));
        while (cur != sent) {
            const uint64_t tag = engine_load_u64((const uint8_t *)(uintptr_t)(cur + 0x08u));
            const uint64_t avail = (0xfffffffffffffff6ull - cur) + tag;
            if (avail >= req) {
                blk = cur;
                break;
            }
            cur = engine_load_u64((const uint8_t *)(uintptr_t)(cur + 0x18u));
        }
        if (blk == 0u) return 0u;
    }

    const uint64_t orig_tag = engine_load_u64((const uint8_t *)(uintptr_t)(blk + 0x08u));
    const uint64_t next_blk = orig_tag - 2ull;
    dlheap_unlink(heap, blk, b);
    engine_store_u64(heap + 0x18u, free_bytes - total);
    engine_store_u64(heap + 0x20u, engine_load_u64(heap + 0x20u) + 1ull);

    const uint64_t split = blk + total;
    if (next_blk <= split) {
        const uint64_t nt = engine_load_u64((const uint8_t *)(uintptr_t)(next_blk + 0x08u));
        engine_store_u64((uint8_t *)(uintptr_t)(next_blk + 0x08u), nt + 2ull);
        engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), orig_tag + 1ull);
        return blk + 0x10u;
    }

    engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), split + 3ull);
    engine_store_u64((uint8_t *)(uintptr_t)(split + 0x08u), orig_tag);
    engine_store_u64((uint8_t *)(uintptr_t)next_blk, split);
    if (split + 0x10u != next_blk) {
        dlheap_insert(heap, split, next_blk - split);
    }
    return blk + 0x10u;
}

static void dlheap_free_core(BbCpu *cpu, uint8_t *heap, uint64_t ptr) {
    if (ptr == 0u) return;

    const uint64_t start = engine_load_u64(heap + 0x08u);
    const uint64_t end = engine_load_u64(heap + 0x10u);
    if (ptr < start || ptr > end) {
        const uint64_t base = g_engine_image_base;
        const uint64_t args[6] = {
            base + ENG_STR_DLHEAP_FILE_OFFSET,
            0x2bbu,
            base + ENG_STR_DLHEAP_OOB_FMT_OFFSET,
            start,
            end,
            ptr,
        };
        if (cpu) {
            bbcpu_call_abi_cpu(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET, 6, args);
        } else {
            bbcpu_call_abi(base + ENG_EVENT_FLAG_ASSERT_OFFSET, 6, args);
        }
    }

    const uint64_t blk = ptr - 0x10u;
    uint64_t tag = engine_load_u64((const uint8_t *)(uintptr_t)(ptr - 0x08u));
    const uint64_t next = tag & ~3ull;
    if ((tag & 1ull) == 0u) {
        const uint64_t base = g_engine_image_base;
        const uint64_t args[3] = {
            base + ENG_STR_DLHEAP_FILE_OFFSET,
            0x2c6u,
            base + ENG_STR_DLHEAP_BAD_FMT_OFFSET,
        };
        if (cpu) {
            bbcpu_call_abi_cpu(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET, 3, args);
        } else {
            bbcpu_call_abi(base + ENG_EVENT_FLAG_ASSERT_OFFSET, 3, args);
        }
    }

    const uint64_t free_bytes = engine_load_u64(heap + 0x18u);
    const uint64_t alloc_count = engine_load_u64(heap + 0x20u);
    engine_store_u64(heap + 0x18u, free_bytes + ((0x10ull - ptr) + next));
    engine_store_u64(heap + 0x20u, alloc_count - 1ull);

    uint64_t cur = blk;
    if ((tag & 2ull) == 0u) {
        cur = engine_load_u64((const uint8_t *)(uintptr_t)blk);
        if (cur + 0x10u != blk) {
            dlheap_unlink(heap, cur, dlheap_bucket(blk - cur));
        }
        tag -= 1ull;
        engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), tag);
    }

    const uint64_t next_tag = engine_load_u64((const uint8_t *)(uintptr_t)(next + 0x08u));
    uint64_t merged_end = 0u;
    if ((next_tag & 1ull) != 0u) {
        engine_store_u64((uint8_t *)(uintptr_t)(cur + 0x08u), next | 2ull);
        engine_store_u64((uint8_t *)(uintptr_t)next, cur);
        engine_store_u64((uint8_t *)(uintptr_t)(next + 0x08u), next_tag - 2ull);
        merged_end = next;
    } else {
        engine_store_u64((uint8_t *)(uintptr_t)(cur + 0x08u), next_tag);
        merged_end = next_tag - 2ull;
        engine_store_u64((uint8_t *)(uintptr_t)merged_end, cur);
        if (next + 0x10u != merged_end) {
            dlheap_unlink(heap, next, dlheap_bucket(merged_end - next));
        }
    }

    dlheap_insert(heap, cur, merged_end - cur);
}

static uint64_t dlheap_alloc_aligned_core(uint8_t *heap, uint64_t size, uint64_t align) {
    if (align == 0u || (align & (align - 1ull)) != 0u) return 0u;
    const uint64_t free_bytes = engine_load_u64(heap + 0x18u);
    if (free_bytes < size) return 0u;
    if (align <= 16ull) {
        return dlheap_alloc_core(heap, size);
    }

    const uint64_t req = dlheap_round_size(size);
    const uint64_t align_mask = align - 1ull;
    const uint64_t neg_align = 0ull - align;
    const uint64_t bm = engine_load_u64(heap);
    uint64_t blk = 0u;
    uint32_t bi = 0u;

    if (align <= 0x3ffull) {
        const uint32_t b = dlheap_bucket(align + req + 8ull);
        const uint64_t higher = bm & (0xfffffffffffffffeull << b);
        if (higher != 0u) {
            bi = (uint32_t)__builtin_ctzll(higher);
            blk = engine_load_u64(heap + ((size_t)bi << 4) + 0x30u);
        }
    }

    if (blk == 0u) {
        const uint32_t b0 = dlheap_bucket(req + 8ull);
        uint64_t cands = bm & (0xffffffffffffffffull << b0);
        while (cands != 0u) {
            bi = (uint32_t)__builtin_ctzll(cands);
            const uint64_t sent = (uint64_t)(uintptr_t)(heap + ((size_t)bi << 4) + 0x18u);
            uint64_t cur = engine_load_u64((const uint8_t *)(uintptr_t)(sent + 0x18u));
            while (cur != sent) {
                const uint64_t next_blk =
                    engine_load_u64((const uint8_t *)(uintptr_t)(cur + 0x08u)) - 2ull;
                const uint64_t next_node =
                    engine_load_u64((const uint8_t *)(uintptr_t)(cur + 0x18u));
                const uint64_t aligned_ptr = (cur + align_mask + 0x10ull) & neg_align;
                if (next_blk > aligned_ptr && ((8ull - aligned_ptr) + next_blk) >= req) {
                    blk = cur;
                    break;
                }
                cur = next_node;
            }
            if (blk != 0u) break;
            cands &= (cands - 1ull);
        }
        if (blk == 0u) return 0u;
    }

    dlheap_unlink(heap, blk, bi);
    const uint64_t total = req + 8ull;
    engine_store_u64(heap + 0x18u, free_bytes - total);
    engine_store_u64(heap + 0x20u, engine_load_u64(heap + 0x20u) + 1ull);

    const uint64_t orig_tag = engine_load_u64((const uint8_t *)(uintptr_t)(blk + 0x08u));
    const uint64_t orig_next = orig_tag - 2ull;
    const uint64_t user_ptr = blk + 0x10u;

    if ((user_ptr & align_mask) != 0u) {
        const uint64_t aligned_ptr = (user_ptr + align_mask) & neg_align;
        const uint64_t new_blk = aligned_ptr - 0x10u;
        const uint64_t tail_blk = aligned_ptr + req - 0x08u;
        engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), aligned_ptr - 0x0eull);
        engine_store_u64((uint8_t *)(uintptr_t)new_blk, blk);
        engine_store_u64((uint8_t *)(uintptr_t)(aligned_ptr - 0x08u), aligned_ptr + req - 7ull);
        if (orig_next == tail_blk) {
            const uint64_t nt = engine_load_u64((const uint8_t *)(uintptr_t)(orig_next + 0x08u));
            engine_store_u64((uint8_t *)(uintptr_t)(orig_next + 0x08u), nt + 2ull);
        } else {
            engine_store_u64((uint8_t *)(uintptr_t)(tail_blk + 0x08u), orig_tag);
            engine_store_u64((uint8_t *)(uintptr_t)orig_next, tail_blk);
            if (tail_blk + 0x10u != orig_next) {
                dlheap_insert(heap, tail_blk, orig_next - tail_blk);
            }
        }
        if (user_ptr != new_blk) {
            dlheap_insert(heap, blk, new_blk - blk);
        }
        return aligned_ptr;
    }

    const uint64_t tail_blk = user_ptr + req - 0x08u;
    if (orig_next <= tail_blk) {
        const uint64_t nt = engine_load_u64((const uint8_t *)(uintptr_t)(orig_next + 0x08u));
        engine_store_u64((uint8_t *)(uintptr_t)(orig_next + 0x08u), nt + 2ull);
        engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), orig_tag + 1ull);
        return user_ptr;
    }

    engine_store_u64((uint8_t *)(uintptr_t)(blk + 0x08u), blk + total + 3ull);
    engine_store_u64((uint8_t *)(uintptr_t)(tail_blk + 0x08u), orig_tag);
    engine_store_u64((uint8_t *)(uintptr_t)orig_next, tail_blk);
    if (tail_blk + 0x10u != orig_next) {
        dlheap_insert(heap, tail_blk, orig_next - tail_blk);
    }
    return user_ptr;
}

static ABI uint64_t native_dlheap_alloc(void *heap, uint64_t size) {
    atomic_fetch_add_explicit(&g_dlheap_alloc_calls, 1u, memory_order_relaxed);
    return dlheap_alloc_core((uint8_t *)heap, size);
}

static void native_dlheap_alloc_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_dlheap_alloc_calls, 1u, memory_order_relaxed);
    regs->r[0] = dlheap_alloc_core((uint8_t *)(uintptr_t)regs->r[7], regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_dlheap_free(void *heap, void *ptr) {
    atomic_fetch_add_explicit(&g_dlheap_free_calls, 1u, memory_order_relaxed);
    dlheap_free_core(NULL, (uint8_t *)heap, (uint64_t)(uintptr_t)ptr);
}

static void native_dlheap_free_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_dlheap_free_calls, 1u, memory_order_relaxed);
    dlheap_free_core(cpu, (uint8_t *)(uintptr_t)regs->r[7], regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI uint64_t native_dlheap_alloc_aligned(void *heap, uint64_t size, uint64_t align) {
    atomic_fetch_add_explicit(&g_dlheap_alloc_aligned_calls, 1u, memory_order_relaxed);
    return dlheap_alloc_aligned_core((uint8_t *)heap, size, align);
}

static void native_dlheap_alloc_aligned_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_dlheap_alloc_aligned_calls, 1u, memory_order_relaxed);
    regs->r[0] = dlheap_alloc_aligned_core((uint8_t *)(uintptr_t)regs->r[7],
                                           regs->r[6], regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * Dinkumware std::sort introsort on 16B {int64_t key; uint64_t val;} (0x20bc120)
 * ============================================================================ */

typedef struct {
    int64_t key;
    uint64_t val;
} EngineSortPair;

static inline void sort_swap(EngineSortPair *a, EngineSortPair *b) {
    const EngineSortPair tmp = *a;
    *a = *b;
    *b = tmp;
}

static inline void sort_med3(EngineSortPair *first, EngineSortPair *mid, EngineSortPair *last) {
    if (mid->key < first->key) sort_swap(mid, first);
    if (last->key < mid->key) {
        sort_swap(last, mid);
        if (mid->key < first->key) sort_swap(mid, first);
    }
}

static inline void sort_guess_median(EngineSortPair *first, EngineSortPair *mid,
                                     EngineSortPair *last) {
    const ptrdiff_t count = last - first;
    if (count > 40) {
        const ptrdiff_t step = (count + 1) / 8;
        sort_med3(first, first + step, first + 2 * step);
        sort_med3(mid - step, mid, mid + step);
        sort_med3(last - 2 * step, last - step, last);
        sort_med3(first + step, mid, last - step);
    } else {
        sort_med3(first, mid, last);
    }
}

static inline void sort_insertion(EngineSortPair *first, EngineSortPair *last) {
    if (first == last) return;
    for (EngineSortPair *next = first + 1; next != last; ++next) {
        const EngineSortPair val = *next;
        if (val.key < first->key) {
            memmove(first + 1, first, (size_t)(next - first) * sizeof(EngineSortPair));
            *first = val;
        } else {
            EngineSortPair *hole = next;
            while (val.key < hole[-1].key) {
                hole[0] = hole[-1];
                --hole;
            }
            *hole = val;
        }
    }
}

static inline void sort_push_heap(EngineSortPair *first, ptrdiff_t hole, ptrdiff_t top,
                                  EngineSortPair val) {
    for (ptrdiff_t idx = (hole - 1) / 2; top < hole && first[idx].key < val.key;
         idx = (hole - 1) / 2) {
        first[hole] = first[idx];
        hole = idx;
    }
    first[hole] = val;
}

static inline void sort_adjust_heap(EngineSortPair *first, ptrdiff_t hole, ptrdiff_t bottom,
                                    EngineSortPair val) {
    const ptrdiff_t top = hole;
    ptrdiff_t idx = 2 * hole + 2;
    while (idx < bottom) {
        if (first[idx].key < first[idx - 1].key) --idx;
        first[hole] = first[idx];
        hole = idx;
        idx = 2 * hole + 2;
    }
    if (idx == bottom) {
        first[hole] = first[bottom - 1];
        hole = bottom - 1;
    }
    sort_push_heap(first, hole, top, val);
}

static inline void sort_heapsort(EngineSortPair *first, EngineSortPair *last) {
    const ptrdiff_t count = last - first;
    if (count < 2) return;
    for (ptrdiff_t hole = count / 2; hole > 0;) {
        --hole;
        const EngineSortPair val = first[hole];
        sort_adjust_heap(first, hole, count, val);
    }
    while (last - first > 1) {
        --last;
        const EngineSortPair val = *last;
        *last = *first;
        sort_adjust_heap(first, 0, last - first, val);
    }
}

static void std_sort_pair16_core(EngineSortPair *first, EngineSortPair *last, int64_t ideal) {
    ptrdiff_t count = last - first;
    while (count > 32 && ideal > 0) {
        EngineSortPair *mid = first + count / 2;
        sort_guess_median(first, mid, last - 1);

        EngineSortPair *pfirst = mid;
        EngineSortPair *plast = mid + 1;
        while (first < pfirst && pfirst[-1].key == pfirst->key) --pfirst;
        while (plast < last && plast->key == pfirst->key) ++plast;

        EngineSortPair *gfirst = plast;
        EngineSortPair *glast = pfirst;
        for (;;) {
            for (; gfirst < last; ++gfirst) {
                if (pfirst->key < gfirst->key) {
                    continue;
                } else if (gfirst->key < pfirst->key) {
                    break;
                } else if (plast != gfirst) {
                    sort_swap(plast, gfirst);
                    ++plast;
                } else {
                    ++plast;
                }
            }
            for (; first < glast; --glast) {
                if (glast[-1].key < pfirst->key) {
                    continue;
                } else if (pfirst->key < glast[-1].key) {
                    break;
                } else if (--pfirst != glast - 1) {
                    sort_swap(pfirst, glast - 1);
                }
            }
            if (glast == first && gfirst == last) break;
            if (glast == first) {
                if (plast != gfirst) sort_swap(pfirst, plast);
                ++plast;
                sort_swap(pfirst, gfirst);
                ++pfirst;
                ++gfirst;
            } else if (gfirst == last) {
                if (--glast != --pfirst) sort_swap(glast, pfirst);
                sort_swap(pfirst, --plast);
            } else {
                sort_swap(gfirst, --glast);
                ++gfirst;
            }
        }

        ideal = (ideal / 2) + (ideal / 4);
        if (pfirst - first < last - plast) {
            std_sort_pair16_core(first, pfirst, ideal);
            first = plast;
        } else {
            std_sort_pair16_core(plast, last, ideal);
            last = pfirst;
        }
        count = last - first;
    }

    if (count > 32) {
        sort_heapsort(first, last);
    } else if (count > 1) {
        sort_insertion(first, last);
    }
}

static ABI void native_std_sort_pair16(void *first, void *last, int64_t ideal) {
    atomic_fetch_add_explicit(&g_std_sort_pair16_calls, 1u, memory_order_relaxed);
    std_sort_pair16_core((EngineSortPair *)first, (EngineSortPair *)last, ideal);
}

static void native_std_sort_pair16_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_std_sort_pair16_calls, 1u, memory_order_relaxed);
    std_sort_pair16_core((EngineSortPair *)(uintptr_t)regs->r[7],
                         (EngineSortPair *)(uintptr_t)regs->r[6],
                         (int64_t)regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * Trivial leaf kernels: 0x207ee80, 0x292a920, 0x292a8e0
 * ============================================================================ */

static ABI uint8_t native_mutex_is_init(const void *mutex) {
    atomic_fetch_add_explicit(&g_mutex_is_init_calls, 1u, memory_order_relaxed);
    return ((const uint8_t *)mutex)[0x10u];
}

static void native_mutex_is_init_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mutex_is_init_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)((const uint8_t *)(uintptr_t)regs->r[7])[0x10u];
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI uint32_t native_ret0_leaf(void) {
    atomic_fetch_add_explicit(&g_ret0_leaf_calls, 1u, memory_order_relaxed);
    return 0u;
}

static void native_ret0_leaf_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_ret0_leaf_calls, 1u, memory_order_relaxed);
    regs->r[0] = 0u;
    regs->rip = engine_pop_ret_rc(regs);
}

static ABI void native_nop_leaf(void) {
    atomic_fetch_add_explicit(&g_nop_leaf_calls, 1u, memory_order_relaxed);
}

static void native_nop_leaf_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_nop_leaf_calls, 1u, memory_order_relaxed);
    regs->rip = engine_pop_ret_rc(regs);
}

static int engine_verify_hash(uint64_t image_base, uint32_t offset, uint32_t size,
                              uint64_t expected_hash) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    return engine_fnv1a_64(code, size) == expected_hash;
}

static int engine_install_one_pair(uint64_t image_base, uint32_t offset, uint32_t size,
                                   uint64_t raw_hash, uint64_t patched_hash,
                                   const void *native_fn, BbNativeRc rc_fn) {
    const uint8_t *code = (const uint8_t *)(uintptr_t)(image_base + offset);
    const uint64_t h = engine_fnv1a_64(code, size);
    if (h != raw_hash && h != patched_hash) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

/* ============================================================================
 * 0x26cfcf0: CG::ResourceBinder::commitVertexBuffers (1490 B)
 * ============================================================================ */

static inline void gnm_update_vsharp(BbCpu *cpu, uint8_t *vsharp_dst, const uint8_t *vsharp_src,
                                     uint8_t *ctx_vtable_base, const uint8_t *buf,
                                     uint32_t stride, uint32_t num_elem, uint64_t vb_off) {
    uint64_t addr;
    uint32_t mtype;
    uint32_t l2;
    if (buf[0x40u] != 0u) {
        addr = eng_call_abi2(cpu, g_engine_image_base + ENG_COMMIT_VB_FALLBACK_OFFSET,
                             (uint64_t)(uintptr_t)ctx_vtable_base,
                             (uint64_t)(uintptr_t)(buf + 0x18u));
        mtype = 0x6eu;
        l2 = 1u;
    } else {
        addr = engine_load_u64(buf + 0x20u);
        mtype = 0x10u;
        l2 = 0u;
    }
    const uint64_t old_base = (uint64_t)engine_load_u32(vsharp_src) |
                              (((uint64_t)engine_load_u32(vsharp_src + 4u) & 0xfffu) << 32);
    memcpy(vsharp_dst, vsharp_src, 16u);
    const uint64_t new_base = addr + (old_base + vb_off);

    /* Inline 0x1070710: setBaseAddress */
    engine_store_u32(vsharp_dst, (uint32_t)new_base);
    uint32_t d1 = (engine_load_u32(vsharp_dst + 4u) & 0xfffff000u) |
                  (uint32_t)((new_base >> 32) & 0xfffu);
    /* Inline 0x1070730: setStride */
    d1 = (d1 & 0xc000ffffu) | ((stride << 16) & 0x3fff0000u);
    /* Inline 0x10707b0: setNumElements */
    engine_store_u32(vsharp_dst + 8u, num_elem);
    /* Inline 0x10710c0: setResourceMemoryType(mtype, 0, l2) */
    const uint32_t d3_hi = (mtype >> 2) & 4u;
    const uint32_t d3 = (engine_load_u32(vsharp_dst + 12u) & 0xc7ffffffu) | (d3_hi << 27);
    engine_store_u32(vsharp_dst + 12u, d3);
    d1 = (d1 & 0xffff0fffu) | ((mtype & 3u) << 14) | (l2 ? 0u : 0x3000u);
    engine_store_u32(vsharp_dst + 4u, d1);
}

static void commit_vertex_buffers_core(BbCpu *cpu, uint8_t *state, uint8_t *ctx,
                                       const uint8_t *vb_table, uint32_t stage,
                                       uint32_t slot_group) {
    const uint64_t base = g_engine_image_base;
    uint8_t *const cmd = ctx + 0x10u;
    const uint32_t dirty = engine_load_u32(state + 0x25a0u);
    const uint32_t m2 = dirty & engine_load_u32(state + 0x25b4u);
    const uint32_t m1 = dirty & engine_load_u32(state + 0x25b0u);

    if (m1 != 0u) {
        const uint64_t stage_off = (uint64_t)stage * 0x640u;
        uint8_t *const stage_dirty_ptr = state + stage_off + 0x30u;
        const uint8_t *const stage_dirty_bit_ptr = state + stage_off + 0x648u;
        uint8_t *const slot_base = state + ((uint64_t)slot_group << 9);

        for (uint32_t rem = m1; rem != 0u;) {
            const uint32_t idx = (uint32_t)__builtin_ctz(rem);
            rem -= 1u << idx;
            const uint8_t *const buf = (const uint8_t *)(uintptr_t)
                engine_load_u64(vb_table + 0x20u + (size_t)idx * 8u);
            if (!buf) continue;
            const uint32_t stride = engine_load_u32(vb_table + 0x120u + (size_t)idx * 4u);
            const uint32_t num_elem = engine_load_u32(buf + 0x2cu) / stride;
            const uint32_t desc = engine_load_u32(state + 0x25b8u + (size_t)idx * 4u);
            const uint32_t first = desc & 0xffu;
            const uint32_t count = (desc >> 8) & 0xffu;
            if (count == 0u) continue;
            const uint64_t vb_off = (uint64_t)engine_load_u32(vb_table + 0x1a0u + (size_t)idx * 4u);
            const uint8_t *map_p = state + 0x2638u + (size_t)first * 4u;
            const uint8_t *vsharp_src = state + 0x26c0u + (size_t)first * 16u;

            for (uint32_t j = 0; j < count; ++j, map_p += 4u, vsharp_src += 16u) {
                const uint32_t val = engine_load_u32(map_p);
                const uint32_t dst_slot = val & 0xffu;
                const uint32_t reg_idx = val >> 8;
                uint8_t *const vsharp_dst = state + 0xa260u + ((size_t)dst_slot << 4);
                gnm_update_vsharp(cpu, vsharp_dst, vsharp_src, ctx + 0xb6f8u, buf,
                                  stride, num_elem, vb_off);
                if ((reg_idx & 0xf0u) <= 0xfu) {
                    eng_call_abi4(cpu, base + ENG_GNM_SET_VSH_SHARP_OFFSET,
                                  (uint64_t)(uintptr_t)cmd, (uint64_t)slot_group,
                                  (uint64_t)(reg_idx & 0xffu),
                                  (uint64_t)(uintptr_t)vsharp_dst);
                } else {
                    const int32_t r = (int32_t)(reg_idx & 0xffu);
                    engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x10) * 4,
                                     engine_load_u32(vsharp_dst + 0u));
                    engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x0f) * 4,
                                     engine_load_u32(vsharp_dst + 4u));
                    engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x0e) * 4,
                                     engine_load_u32(vsharp_dst + 8u));
                    engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x0d) * 4,
                                     engine_load_u32(vsharp_dst + 12u));
                    engine_store_u64(stage_dirty_ptr,
                                     engine_load_u64(stage_dirty_ptr) |
                                     engine_load_u64(stage_dirty_bit_ptr));
                }
            }
        }
        engine_store_u32(state + 0x25a0u, engine_load_u32(state + 0x25a0u) & ~m1);
    }

    if (m2 != 0u) {
        for (uint32_t rem = m2; rem != 0u;) {
            const uint32_t idx = (uint32_t)__builtin_ctz(rem);
            rem -= 1u << idx;
            const uint8_t *const buf = (const uint8_t *)(uintptr_t)
                engine_load_u64(vb_table + 0x20u + (size_t)idx * 8u);
            if (!buf) continue;
            const uint32_t stride = engine_load_u32(vb_table + 0x120u + (size_t)idx * 4u);
            const uint32_t num_elem = engine_load_u32(buf + 0x2cu) / stride;
            const uint32_t desc = engine_load_u32(state + 0x25b8u + (size_t)idx * 4u);
            const uint32_t first = desc & 0xffu;
            const uint32_t count = (desc >> 8) & 0xffu;
            if (count == 0u) continue;
            const uint64_t vb_off = (uint64_t)engine_load_u32(vb_table + 0x1a0u + (size_t)idx * 4u);
            const uint8_t *map_p = state + 0x2638u + (size_t)first * 4u;
            const uint8_t *vsharp_src = state + 0x26c0u + (size_t)first * 16u;

            for (uint32_t j = 0; j < count; ++j, map_p += 4u, vsharp_src += 16u) {
                const uint32_t dst_slot = (uint32_t)map_p[0];
                uint8_t *const vsharp_dst = state + 0xa260u + ((size_t)dst_slot << 4);
                gnm_update_vsharp(cpu, vsharp_dst, vsharp_src, ctx + 0xb6f8u, buf,
                                  stride, num_elem, vb_off);
            }
        }

        const uint64_t off_bytes = (uint64_t)state[0x28ccu] << 4;
        const uint64_t len_bytes = (uint64_t)state[0x28cdu] << 4;
        uint64_t handle = (uint64_t)(uintptr_t)cmd;
        const uint64_t total_size = off_bytes + len_bytes;
        const uint64_t dst = g_has_alloc_bucket
            ? alloc_bucket_core(cpu, ctx + 0xb3e0u, &handle, total_size)
            : eng_call_abi3(cpu, base + ENG_UPLOAD_ALLOC_BUCKET_OFFSET,
                            (uint64_t)(uintptr_t)(ctx + 0xb3e0u),
                            (uint64_t)(uintptr_t)&handle, total_size);
        if (dst != 0u) {
            if (g_direct_upload_memcpy) {
                runtime_guest_memcpy((void *)(uintptr_t)(dst + off_bytes),
                                     state + 0xa260u + off_bytes, (size_t)len_bytes);
            } else {
                eng_call_abi3(cpu, base + ENG_UPLOAD_MEMCPY_PLT_OFFSET,
                              dst + off_bytes,
                              (uint64_t)(uintptr_t)(state + 0xa260u + off_bytes),
                              len_bytes);
            }
        }
        const uint32_t reg = engine_load_u32(
            (const uint8_t *)(uintptr_t)engine_load_u64(state + 0x28c0u));
        if ((reg & 0xf0u) <= 0xfu) {
            eng_call_abi4(cpu, base + ENG_GNM_SET_PTR_USER_OFFSET,
                          (uint64_t)(uintptr_t)cmd, (uint64_t)slot_group,
                          (uint64_t)(reg & 0xffu), dst);
        } else {
            const int32_t r = (int32_t)(reg & 0xffu);
            uint8_t *const slot_base = state + ((uint64_t)slot_group << 9);
            engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x10) * 4, (uint32_t)dst);
            engine_store_u32(slot_base + 0xa4a0u + (ptrdiff_t)(r - 0x0f) * 4,
                             (uint32_t)(dst >> 32));
            const uint64_t stage_off = (uint64_t)stage * 0x640u;
            engine_store_u64(state + stage_off + 0x30u,
                             engine_load_u64(state + stage_off + 0x30u) |
                             engine_load_u64(state + stage_off + 0x648u));
        }
        engine_store_u32(state + 0x25a0u, engine_load_u32(state + 0x25a0u) & ~m2);
    }
}

static BbEngineCommitVbPreHook g_commit_vb_pre_hook = NULL;

void runtime_engine_native_set_commit_vb_pre_hook(BbEngineCommitVbPreHook fn) {
    __atomic_store_n(&g_commit_vb_pre_hook, fn, __ATOMIC_RELEASE);
}

static ABI void native_commit_vertex_buffers(void *state, void *ctx, const void *vb_table,
                                             uint32_t stage, uint32_t slot_group) {
    atomic_fetch_add_explicit(&g_commit_vb_calls, 1u, memory_order_relaxed);
    BbEngineCommitVbPreHook pre = __atomic_load_n(&g_commit_vb_pre_hook, __ATOMIC_ACQUIRE);
    if (pre) {
        pre((uint64_t)(uintptr_t)state, (uint64_t)(uintptr_t)ctx,
            (uint64_t)(uintptr_t)vb_table, stage, slot_group);
    }
    commit_vertex_buffers_core(NULL, (uint8_t *)state, (uint8_t *)ctx,
                               (const uint8_t *)vb_table, stage, slot_group);
}

static void native_commit_vertex_buffers_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_commit_vb_calls, 1u, memory_order_relaxed);
    BbEngineCommitVbPreHook pre = __atomic_load_n(&g_commit_vb_pre_hook, __ATOMIC_ACQUIRE);
    if (pre) {
        pre(regs->r[7], regs->r[6], regs->r[2], (uint32_t)regs->r[1], (uint32_t)regs->r[8]);
    }
    commit_vertex_buffers_core(cpu, (uint8_t *)(uintptr_t)regs->r[7],
                               (uint8_t *)(uintptr_t)regs->r[6],
                               (const uint8_t *)(uintptr_t)regs->r[2],
                               (uint32_t)regs->r[1], (uint32_t)regs->r[8]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x207ee90: DL::LightMutex::lock (226 B)
 * 0x207f070: DL::LightMutex::unlock (124 B)
 * ============================================================================ */

static inline uint8_t sync_check_initialized(BbCpu *cpu, const uint8_t *obj) {
    const uint64_t base = g_engine_image_base;
    const uint64_t vfn = engine_load_u64((const uint8_t *)(uintptr_t)(engine_load_u64(obj) + 0x10u));
    if (g_has_mutex_is_init && vfn == base + ENG_MUTEX_IS_INIT_OFFSET) {
        return obj[0x10u];
    }
    return (uint8_t)eng_call_abi1(cpu, vfn, (uint64_t)(uintptr_t)obj);
}

static int32_t light_mutex_lock_core(BbCpu *cpu, uint8_t *self) {
    const uint64_t base = g_engine_image_base;
    if (sync_check_initialized(cpu, self) == 0u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_LMUTEX_FILE_OFFSET, 0x7eu,
                      base + ENG_STR_LMUTEX_NOT_INIT_OFFSET);
    }
    uint8_t *const mtx = self + 0x08u;
    const int32_t rc = g_host_mutex_lock
        ? g_host_mutex_lock(mtx)
        : (int32_t)eng_call_abi1(cpu, base + ENG_MUTEX_LOCK_PLT_OFFSET,
                                 (uint64_t)(uintptr_t)mtx);
    if (rc == 0) return 0;
    if (rc == (int32_t)0x8002003cu) return -3;
    if (rc == (int32_t)0x8002000bu) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_PMUTEX_FILE_OFFSET, 0x80u,
                      base + ENG_STR_PMUTEX_EDEADLK_OFFSET);
    } else if (rc == (int32_t)0x80020016u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_PMUTEX_FILE_OFFSET, 0x82u,
                      base + ENG_STR_PMUTEX_EINVAL_OFFSET);
    } else if (rc == (int32_t)0x80020023u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_PMUTEX_FILE_OFFSET, 0x84u,
                      base + ENG_STR_PMUTEX_EAGAIN_OFFSET);
    } else {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_PMUTEX_FILE_OFFSET, 0x86u,
                      base + ENG_STR_PMUTEX_RUNTIME_OFFSET);
    }
    return 0;
}

static ABI int32_t native_light_mutex_lock(void *self) {
    atomic_fetch_add_explicit(&g_lmutex_lock_calls, 1u, memory_order_relaxed);
    return light_mutex_lock_core(NULL, (uint8_t *)self);
}

static void native_light_mutex_lock_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_lmutex_lock_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)(uint32_t)light_mutex_lock_core(cpu, (uint8_t *)(uintptr_t)regs->r[7]);
    regs->rip = engine_pop_ret_rc(regs);
}

static int32_t light_mutex_unlock_core(BbCpu *cpu, uint8_t *self) {
    const uint64_t base = g_engine_image_base;
    if (sync_check_initialized(cpu, self) == 0u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_LMUTEX_FILE_OFFSET, 0x99u,
                      base + ENG_STR_LMUTEX_NOT_INIT_OFFSET);
    }
    uint8_t *const mtx = self + 0x08u;
    const int32_t rc = g_host_mutex_unlock
        ? g_host_mutex_unlock(mtx)
        : (int32_t)eng_call_abi1(cpu, base + ENG_MUTEX_UNLOCK_PLT_OFFSET,
                                 (uint64_t)(uintptr_t)mtx);
    if (rc != 0 && rc != (int32_t)0x80020001u) {
        if (rc == (int32_t)0x80020016u) {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_PMUTEX_FILE_OFFSET, 0xc0u,
                          base + ENG_STR_PMUTEX_EINVAL_OFFSET);
        } else {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_PMUTEX_FILE_OFFSET, 0xc5u,
                          base + ENG_STR_PMUTEX_RUNTIME_OFFSET);
        }
    }
    return 0;
}

static ABI int32_t native_light_mutex_unlock(void *self) {
    atomic_fetch_add_explicit(&g_lmutex_unlock_calls, 1u, memory_order_relaxed);
    return light_mutex_unlock_core(NULL, (uint8_t *)self);
}

static void native_light_mutex_unlock_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_lmutex_unlock_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)(uint32_t)light_mutex_unlock_core(cpu, (uint8_t *)(uintptr_t)regs->r[7]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x21c4200: FD4::MaterialParameters::hasX (71 B)
 * 0x21c41a0: FD4::MaterialParameters::end (82 B)
 * ============================================================================ */

static uint8_t mat_has_x_core(BbCpu *cpu, const uint8_t *self) {
    const uint64_t base = g_engine_image_base;
    const uint64_t end = engine_load_u64(self + 0xc0u);
    for (uint64_t cur = engine_load_u64(self + 0xb8u); cur != end; cur += 8u) {
        const uint64_t elem = engine_load_u64((const uint8_t *)(uintptr_t)cur);
        const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)elem);
        const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x40u));
        if (g_has_ret0_leaf && fn == base + ENG_RET0_LEAF_OFFSET) continue;
        if ((uint8_t)eng_call_abi1(cpu, fn, elem) != 0u) return 1u;
    }
    return 0u;
}

static ABI uint8_t native_mat_has_x(const void *self) {
    atomic_fetch_add_explicit(&g_mat_has_x_calls, 1u, memory_order_relaxed);
    return mat_has_x_core(NULL, (const uint8_t *)self);
}

static void native_mat_has_x_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_has_x_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)mat_has_x_core(cpu, (const uint8_t *)(uintptr_t)regs->r[7]);
    regs->rip = engine_pop_ret_rc(regs);
}

static void mat_end_core(BbCpu *cpu, const uint8_t *self, uint64_t a1, uint64_t a2) {
    const uint64_t base = g_engine_image_base;
    const uint64_t begin = engine_load_u64(self + 0xb8u);
    uint64_t cur = engine_load_u64(self + 0xc0u);
    while (cur != begin) {
        cur -= 8u;
        const uint64_t elem = engine_load_u64((const uint8_t *)(uintptr_t)cur);
        const uint64_t vtbl = engine_load_u64((const uint8_t *)(uintptr_t)elem);
        const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x20u));
        if (g_has_nop_leaf && fn == base + ENG_NOP_LEAF_OFFSET) continue;
        eng_call_abi3(cpu, fn, elem, a1, a2);
    }
}

static ABI void native_mat_end(const void *self, uint64_t a1, uint64_t a2) {
    atomic_fetch_add_explicit(&g_mat_end_calls, 1u, memory_order_relaxed);
    mat_end_core(NULL, (const uint8_t *)self, a1, a2);
}

static void native_mat_end_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_end_calls, 1u, memory_order_relaxed);
    mat_end_core(cpu, (const uint8_t *)(uintptr_t)regs->r[7], regs->r[6], regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x207b720: DL::Heap::ofPointer (338 B)
 * Accepts both raw eboot.elf (0x64) and post-patch_fs_loads (0x65) hashes.
 * ============================================================================ */

static uint64_t heap_of_pointer_core(BbCpu *cpu, uint64_t ptr, uint64_t tcb) {
    const uint64_t base = g_engine_image_base;
    uint64_t mgr = 0u;
    if (g_has_heap_mgr_fast) {
        const uint8_t init_flag = __atomic_load_n(
            (const uint8_t *)(uintptr_t)(base + ENG_HEAP_MGR_INIT_OFFSET), __ATOMIC_ACQUIRE);
        if (init_flag != 0u) {
            const uint64_t cached_mgr = __atomic_load_n(
                (const uint64_t *)(uintptr_t)(base + ENG_HEAP_MGR_PTR_OFFSET), __ATOMIC_ACQUIRE);
            if (cached_mgr != 0u) {
                mgr = cached_mgr;
            }
        }
    }
    if (mgr == 0u) {
        mgr = bbcpu_call_abi_cpu(cpu, base + ENG_HEAP_GET_MGR_OFFSET, 0, NULL);
    }

    if (tcb != 0u) {
        const uint64_t tls_off =
            engine_load_u64((const uint8_t *)(uintptr_t)(base + ENG_HEAP_TLS_SLOT_OFFSET));
        const uint64_t node = engine_load_u64((const uint8_t *)(uintptr_t)(tcb + tls_off));
        if (node != 0u) {
            const uint8_t *np = (const uint8_t *)(uintptr_t)node;
            if (engine_load_u64(np) <= ptr && ptr < engine_load_u64(np + 8u)) {
                return node + 0x20u;
            }
        }
    }

    uint8_t *const rw = (uint8_t *)(uintptr_t)(mgr + 0x470u);
    if (g_host_rw_rdlock && g_host_rw_unlock) {
        if (sync_check_initialized(cpu, rw) == 0u) {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_RWLOCK_FILE_OFFSET, 0x15au,
                          base + ENG_STR_RWLOCK_NOT_CREATED_OFFSET);
        }
        const int32_t lr = g_host_rw_rdlock(rw + 0x08u);
        if (lr == (int32_t)0x80020016u) {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_RWLOCK_FILE_OFFSET, 0x16bu,
                          base + ENG_STR_RWLOCK_INVALID_OFFSET);
        } else if (lr == (int32_t)0x80020023u) {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_RWLOCK_FILE_OFFSET, 0x16du,
                          base + ENG_STR_RWLOCK_MAX_OFFSET);
        } else if (lr == (int32_t)0x8002000bu) {
            eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                          base + ENG_STR_RWLOCK_FILE_OFFSET, 0x16fu,
                          base + ENG_STR_RWLOCK_DEADLK_OFFSET);
        }
    } else {
        eng_call_abi2(cpu, base + ENG_HEAP_RDLOCK_FN_OFFSET,
                      (uint64_t)(uintptr_t)rw, 0xffffffffull);
    }

    const uint8_t *const vec = (const uint8_t *)(uintptr_t)
        engine_load_u64((const uint8_t *)(uintptr_t)(mgr + 0x468u));
    const uint64_t begin = engine_load_u64(vec + 0x08u);
    uint64_t cur = engine_load_u64(vec + 0x10u);
    uint64_t found = 0u;
    int hit = 0;
    while (cur != begin) {
        const uint8_t *const entry = (const uint8_t *)(uintptr_t)(cur - 0x18u);
        if (engine_load_u64(entry + 0x08u) <= ptr && ptr < engine_load_u64(entry + 0x10u)) {
            found = engine_load_u64(entry);
            hit = 1;
            break;
        }
        cur -= 0x18u;
    }

    if (sync_check_initialized(cpu, rw) == 0u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_RWLOCK_FILE_OFFSET, 0x130u,
                      base + ENG_STR_RWLOCK_NOT_CREATED_OFFSET);
    }
    uint8_t *const rw_raw = (uint8_t *)(uintptr_t)(mgr + 0x478u);
    const int32_t ur = g_host_rw_unlock
        ? g_host_rw_unlock(rw_raw)
        : (int32_t)eng_call_abi1(cpu, base + ENG_RWLOCK_UNLOCK_PLT_OFFSET,
                                 (uint64_t)(uintptr_t)rw_raw);
    if (ur == (int32_t)0x80020016u) {
        eng_call_abi3(cpu, base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      base + ENG_STR_RWLOCK_FILE_OFFSET, 0x13bu,
                      base + ENG_STR_RWLOCK_INVALID_OFFSET);
    }
    if (hit) return found;
    return eng_call_abi1(cpu, base + ENG_HEAP_MISS_FN_OFFSET, ptr);
}

static ABI uint64_t native_heap_of_pointer(uint64_t ptr) {
    atomic_fetch_add_explicit(&g_heap_of_ptr_calls, 1u, memory_order_relaxed);
    return heap_of_pointer_core(NULL, ptr, 0u);
}

static void native_heap_of_pointer_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_heap_of_ptr_calls, 1u, memory_order_relaxed);
    uint64_t tcb = 0u;
    memcpy(&tcb, (const uint8_t *)cpu + BBCPU_OFF_TCB, sizeof(tcb));
    regs->r[0] = heap_of_pointer_core(cpu, regs->r[7], tcb);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x26ae840: CG::ResourceMap::find (192 B, pure leaf)
 * ============================================================================ */

static uint64_t res_map_find_core(const uint8_t *map, const uint8_t *key_obj) {
    const uint64_t key = (uint64_t)(uintptr_t)key_obj;
    const uint16_t eidx = engine_load_u16(map + 0x18u);
    const uint64_t buckets_addr = engine_load_u64(map + 0x08u);
    if (eidx <= 0xfu) {
        if (buckets_addr == 0u) return engine_load_u64(key_obj + 0x08u);
        const uint8_t *const cache = (const uint8_t *)(uintptr_t)engine_load_u64(key_obj + 0x38u);
        const uint32_t pos = (uint32_t)engine_load_u16(cache + (size_t)eidx * 2u) - 1u;
        if (engine_load_u32(map + 0x10u) <= pos) return engine_load_u64(key_obj + 0x08u);
        const uint8_t *const buckets = (const uint8_t *)(uintptr_t)buckets_addr;
        const uint64_t baddr = engine_load_u64(buckets + (size_t)(pos >> 7) * 8u);
        if (baddr != 0u) {
            const uint8_t *const slot =
                (const uint8_t *)(uintptr_t)(baddr + ((size_t)(pos & 0x7fu) << 4));
            if (engine_load_u64(slot) == key) return engine_load_u64(slot + 0x08u);
        }
        return engine_load_u64(key_obj + 0x08u);
    }
    if (buckets_addr == 0u) return engine_load_u64(key_obj + 0x08u);
    const uint32_t count = engine_load_u32(map + 0x10u);
    const uint32_t tail_limit = count ? (((count + 0x7fu) & 0x7fu) + 1u) : 0u;
    for (const uint8_t *bp = (const uint8_t *)(uintptr_t)buckets_addr;; bp += 8u) {
        const uint64_t baddr = engine_load_u64(bp);
        if (baddr == 0u) return engine_load_u64(key_obj + 0x08u);
        const uint32_t limit = engine_load_u64(bp + 8u) ? 128u : tail_limit;
        const uint8_t *cand = (const uint8_t *)(uintptr_t)baddr;
        for (uint32_t i = 0; i < limit; ++i, cand += 16u) {
            if (engine_load_u64(cand) == key) return engine_load_u64(cand + 0x08u);
        }
    }
}

static ABI uint64_t native_res_map_find(const void *map, const void *key_obj) {
    atomic_fetch_add_explicit(&g_res_map_find_calls, 1u, memory_order_relaxed);
    return res_map_find_core((const uint8_t *)map, (const uint8_t *)key_obj);
}

static void native_res_map_find_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_res_map_find_calls, 1u, memory_order_relaxed);
    regs->r[0] = res_map_find_core((const uint8_t *)(uintptr_t)regs->r[7],
                                   (const uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x26d04e0: CG::ResourceBinder::bindGraphicsStage (372 B, pure leaf)
 * ============================================================================ */

static uint8_t bind_gfx_stage_core(uint8_t *state, uint32_t stage, const uint8_t *prog) {
    uint8_t *const s = state + (uint64_t)stage * 0x640u;
    if (engine_load_u64(s + 0x38u) == (uint64_t)(uintptr_t)prog) return 0u;
    if (!prog) {
        engine_store_u64(s + 0x70u, 0u);
        engine_store_u64(s + 0x68u, 0u);
        engine_store_u64(s + 0x60u, 0u);
        engine_store_u64(s + 0x30u, 0u);
        engine_store_u64(s + 0x38u, 0u);
        return 1u;
    }
    const uint8_t *const ptrs = (const uint8_t *)(uintptr_t)engine_load_u64(prog + 0xd8u);

    uint64_t m0 = engine_load_u64(prog + 0x00u);
    engine_store_u64(s + 0x60u, m0);
    while (m0) {
        const uint32_t b = (uint32_t)__builtin_ctzll(m0);
        const uint32_t pi = (uint32_t)prog[0x18u + b];
        engine_store_u64(s + 0x78u + (size_t)b * 8u, engine_load_u64(ptrs + (size_t)pi * 8u));
        m0 -= 1ull << b;
    }
    uint64_t m1 = engine_load_u64(prog + 0x08u);
    engine_store_u64(s + 0x68u, m1);
    while (m1) {
        const uint32_t b = (uint32_t)__builtin_ctzll(m1);
        const uint32_t pi = (uint32_t)prog[0x58u + b];
        engine_store_u64(s + 0x278u + (size_t)b * 8u, engine_load_u64(ptrs + (size_t)pi * 8u));
        m1 -= 1ull << b;
    }
    uint64_t m2 = engine_load_u64(prog + 0x10u);
    engine_store_u64(s + 0x70u, m2);
    while (m2) {
        const uint32_t b = (uint32_t)__builtin_ctzll(m2);
        const uint32_t pi = (uint32_t)prog[0x98u + b];
        engine_store_u64(s + 0x478u + (size_t)b * 8u, engine_load_u64(ptrs + (size_t)pi * 8u));
        m2 -= 1ull << b;
    }
    engine_store_u64(s + 0x30u, UINT64_MAX);
    const uint32_t sh0 = (uint32_t)prog[0xd3u];
    engine_store_u64(s + 0x648u, (sh0 < 64u) ? (1ull << sh0) : 0ull);
    const uint32_t sh1 = (uint32_t)prog[0xd4u];
    engine_store_u64(s + 0x650u, (sh1 < 64u) ? (1ull << sh1) : 0ull);
    engine_store_u64(s + 0x38u, (uint64_t)(uintptr_t)prog);
    return 1u;
}

static ABI uint8_t native_bind_gfx_stage(void *state, uint32_t stage, const void *prog) {
    atomic_fetch_add_explicit(&g_bind_gfx_stage_calls, 1u, memory_order_relaxed);
    return bind_gfx_stage_core((uint8_t *)state, stage, (const uint8_t *)prog);
}

static void native_bind_gfx_stage_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_bind_gfx_stage_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)bind_gfx_stage_core((uint8_t *)(uintptr_t)regs->r[7],
                                                (uint32_t)regs->r[6],
                                                (const uint8_t *)(uintptr_t)regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x268f210: Buffer/Array Zero-Clear (67 B)
 * ============================================================================ */

static void zero_clear_core(const uint8_t *obj) {
    const uint64_t begin = engine_load_u64(obj + 0x18u);
    const uint64_t end = engine_load_u64(obj + 0x20u);
    const int32_t n = (int32_t)((end - begin) >> 2);
    if (n > 0) memset((void *)(uintptr_t)begin, 0, (size_t)n * 4u);
    const uint64_t sz = engine_load_u64(obj + 0x40u);
    const uint64_t dst = engine_load_u64(obj + 0x48u);
    if (sz != 0u) memset((void *)(uintptr_t)dst, 0, (size_t)sz);
}

static ABI void native_zero_clear(const void *obj) {
    atomic_fetch_add_explicit(&g_zero_clear_calls, 1u, memory_order_relaxed);
    zero_clear_core((const uint8_t *)obj);
}

static void native_zero_clear_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_zero_clear_calls, 1u, memory_order_relaxed);
    zero_clear_core((const uint8_t *)(uintptr_t)regs->r[7]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x26d1f80: CG::OutputMergerState::applyClearColors (386 B)
 * ============================================================================ */

static void apply_clear_colors_core(BbCpu *cpu, uint8_t *state, uint8_t *ctx) {
    const uint64_t base = g_engine_image_base;
    uint8_t count = state[0x146u];
    if (count == 0u) return;
    uint8_t *const cmd = ctx + 0x10u;
    uint32_t flags = engine_load_u32(state + 0x188u);

    for (uint32_t i = 0; i < (uint32_t)count; ++i) {
        const uint64_t bank = (uint64_t)(flags & 1u);
        const uint64_t rt = engine_load_u64(state + bank * 0x48u + (size_t)i * 8u + 0x60u);
        if (rt + 1ull < 2ull) continue;
        const uint32_t bit = 1u << (i & 31u);
        if (((flags >> 4) & bit & 0xffu) == 0u) continue;

        uint32_t clear[2] = {0u, 0u};
        const uint64_t color = engine_load_u64(state + (size_t)i * 8u + 0x100u);
        const uint32_t fmt = engine_load_u32((const uint8_t *)(uintptr_t)(rt + 0x3cu));
        const uint64_t fmt_bytes = g_has_fmt_bytes
            ? (((fmt - 1u) <= 0x62u)
                   ? engine_load_u64((const uint8_t *)(uintptr_t)(
                         base + ENG_FMT_BYTES_TABLE_OFFSET + (size_t)(fmt - 1u) * 8u))
                   : 0ull)
            : eng_call_abi1(cpu, base + ENG_FMT_BYTES_OFFSET, (uint64_t)fmt);
        const uint32_t bits = (uint32_t)(fmt_bytes << 3);
        if (bits == 64u) {
            clear[0] = (uint32_t)color;
            clear[1] = (uint32_t)(color >> 32);
        } else if (bits == 32u) {
            clear[0] = ((uint32_t)(color >> 8) & 0x000000ffu) |
                       ((uint32_t)(color >> 16) & 0x0000ff00u) |
                       ((uint32_t)(color >> 24) & 0x00ff0000u) |
                       ((uint32_t)(color >> 32) & 0xff000000u);
        }

        eng_call_abi3(cpu, base + ENG_GNM_SET_CLEAR_COLOR_OFFSET,
                      (uint64_t)(uintptr_t)cmd, (uint64_t)i,
                      (uint64_t)(uintptr_t)clear);
        engine_store_u64(state + (size_t)i * 8u + 0x148u,
                         engine_load_u64(state + (size_t)i * 8u + 0x100u));
        flags = (((bit << 4) | 0xfffff00fu) ^ 0xff0u) & engine_load_u32(state + 0x188u);
        engine_store_u32(state + 0x188u, flags);
        count = state[0x146u];
    }
}

static ABI void native_apply_clear_colors(void *state, void *ctx) {
    atomic_fetch_add_explicit(&g_apply_clear_colors_calls, 1u, memory_order_relaxed);
    apply_clear_colors_core(NULL, (uint8_t *)state, (uint8_t *)ctx);
}

static void native_apply_clear_colors_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_apply_clear_colors_calls, 1u, memory_order_relaxed);
    apply_clear_colors_core(cpu, (uint8_t *)(uintptr_t)regs->r[7],
                            (uint8_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x12ec5a0: Linked-list flag query (191 B, pure leaf)
 * ============================================================================ */

static uint32_t list_flag_query_core(const uint8_t *root, uint8_t target) {
    const uint8_t *cur = root;
    const uint8_t *node = NULL;
    for (;;) {
        node = (const uint8_t *)(uintptr_t)engine_load_u64(cur);
        if (!node) {
            uint32_t res = 1u;
            if (target == 0u &&
                engine_load_i32(root + 0x18u) <= engine_load_i32(root + 0x1cu)) {
                res = 2u;
            }
            return res;
        }
        cur = node + 0x18u;
        if (node[0x08u] == target) break;
    }

    const uint8_t *p = (const uint8_t *)(uintptr_t)engine_load_u64(node + 0x10u);
    uint32_t res = 1u;
    if ((int8_t)target < 0) {
        while (p != NULL) {
            const uint8_t fl = p[0x18u];
            if (fl & 1u) {
                res = 1u;
                if (fl & 2u) return res;
            } else {
                res = 1u;
                if (p[0x10u] & 1u) return res;
            }
            p = (const uint8_t *)(uintptr_t)engine_load_u64(p + 0x08u);
            res = 0u;
        }
        return res;
    }

    while (p != NULL) {
        const uint8_t fl = p[0x18u];
        res = 0u;
        if (fl & 1u) {
            if ((fl & 2u) == 0u) break;
        } else {
            if ((p[0x10u] & 1u) == 0u) break;
        }
        p = (const uint8_t *)(uintptr_t)engine_load_u64(p + 0x08u);
        res = 1u;
    }
    if (target == 0u && engine_load_i32(root + 0x18u) <= engine_load_i32(root + 0x1cu)) {
        res = 2u;
    }
    return res;
}

static ABI uint32_t native_list_flag_query(const void *root, uint32_t target) {
    atomic_fetch_add_explicit(&g_list_flag_query_calls, 1u, memory_order_relaxed);
    return list_flag_query_core((const uint8_t *)root, (uint8_t)target);
}

static void native_list_flag_query_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_list_flag_query_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)list_flag_query_core((const uint8_t *)(uintptr_t)regs->r[7],
                                                (uint8_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x0f89b60: Strided 0x88-byte vector lookup (84 B, pure leaf)
 * ============================================================================ */

static uint64_t vec88_find_core(const uint8_t *vec, uint32_t key) {
    if (key == 0u) return 0u;
    const uint64_t begin = engine_load_u64(vec + 0x18u);
    const uint64_t end = engine_load_u64(vec + 0x20u);
    const int32_t count = (int32_t)((uint32_t)((end - begin) >> 3) * 0xf0f0f0f1u);
    for (int32_t i = 0; i < count; ++i) {
        const uint64_t elem = begin + (uint64_t)(uint32_t)i * 0x88u;
        if (engine_load_u32((const uint8_t *)(uintptr_t)elem) == key) {
            return elem + 4u;
        }
    }
    return 0u;
}

static ABI uint64_t native_vec88_find(const void *vec, uint32_t key) {
    atomic_fetch_add_explicit(&g_vec88_find_calls, 1u, memory_order_relaxed);
    return vec88_find_core((const uint8_t *)vec, key);
}

static void native_vec88_find_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_vec88_find_calls, 1u, memory_order_relaxed);
    regs->r[0] = vec88_find_core((const uint8_t *)(uintptr_t)regs->r[7],
                                 (uint32_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x20e77f0: DL::vsnprintf wide-string emitter (253 B)
 * Guest wchar_t is UTF-16 (uint16_t); uses inline UTF-16 length loop.
 * ============================================================================ */

static size_t eng_utf16_len(const uint16_t *s) {
    size_t n = 0u;
    while (s[n] != 0u) ++n;
    return n;
}

static uint8_t vsnprintf_wide_core(uint8_t *ctx, const uint16_t *str) {
    const uint16_t *s = str ? str : (const uint16_t *)(uintptr_t)(
        g_engine_image_base + ENG_STR_WIDE_NULL_OFFSET);
    const int32_t slen = (int32_t)eng_utf16_len(s);
    int32_t cap = engine_load_i32(ctx + 0x10u);
    const int32_t width = engine_load_i32(ctx + 0x1cu);
    const uint32_t prec = engine_load_u32(ctx + 0x20u);
    int32_t emit = (cap > slen) ? slen : (cap - 1);
    if ((uint32_t)emit > prec) emit = (int32_t)prec;
    if (cap < width) return 0u;

    const uint32_t flags = engine_load_u32(ctx + 0x18u);
    int32_t pad = width;
    if ((flags & 0x10u) == 0u) {
        int32_t esi = width - 1;
        if (emit < width) {
            const uint16_t fill = (uint16_t)(((flags << 4) & 0x10u) | 0x20u);
            for (;;) {
                cap = engine_load_i32(ctx + 0x10u);
                if (cap <= 0) break;
                engine_store_i32(ctx + 0x10u, cap - 1);
                if (ctx[0x28u] == 0u) {
                    engine_store_u16((uint8_t *)(uintptr_t)engine_load_u64(ctx + 0x08u), fill);
                }
                engine_store_u64(ctx + 0x08u, engine_load_u64(ctx + 0x08u) + 2u);
                if (emit >= esi) {
                    --esi;
                    break;
                }
                --esi;
            }
        }
        pad = esi;
    }

    while (emit > 0 && engine_load_i32(ctx + 0x10u) > 0) {
        --emit;
        if (ctx[0x28u] == 0u) {
            const uint16_t ch = *s++;
            engine_store_u16((uint8_t *)(uintptr_t)engine_load_u64(ctx + 0x08u), ch);
        }
        engine_store_i32(ctx + 0x10u, engine_load_i32(ctx + 0x10u) - 1);
        engine_store_u64(ctx + 0x08u, engine_load_u64(ctx + 0x08u) + 2u);
        --pad;
    }

    while (pad > 0 && engine_load_i32(ctx + 0x10u) > 0) {
        --pad;
        engine_store_i32(ctx + 0x10u, engine_load_i32(ctx + 0x10u) - 1);
        if (ctx[0x28u] == 0u) {
            engine_store_u16((uint8_t *)(uintptr_t)engine_load_u64(ctx + 0x08u), 0x20u);
        }
        engine_store_u64(ctx + 0x08u, engine_load_u64(ctx + 0x08u) + 2u);
    }
    return 1u;
}

static ABI uint8_t native_vsnprintf_wide(void *ctx, const void *str) {
    atomic_fetch_add_explicit(&g_vsnprintf_wide_calls, 1u, memory_order_relaxed);
    return vsnprintf_wide_core((uint8_t *)ctx, (const uint16_t *)str);
}

static void native_vsnprintf_wide_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_vsnprintf_wide_calls, 1u, memory_order_relaxed);
    regs->r[0] = (uint64_t)vsnprintf_wide_core((uint8_t *)(uintptr_t)regs->r[7],
                                               (const uint16_t *)(uintptr_t)regs->r[6]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* ============================================================================
 * 0x20e2ff0: DL::Encoding::multibyteToWideLength (756 B)
 * ============================================================================ */

static uint64_t mb_to_wide_len_core(const uint8_t *src, uint64_t len, const uint8_t *enc_ptr) {
    if (len == 0u) len = (uint64_t)strlen((const char *)src) + 1u;
    uint64_t count = 0u;
    switch (*enc_ptr) {
    case 0u: {
        while (len != 0u) {
            const uint8_t c0 = src[0];
            if (c0 == 0u) return count + 1u;
            if ((int8_t)c0 >= 0) {
                src += 1u;
                len -= 1u;
            } else if ((c0 & 0xe0u) == 0xc0u) {
                if (len < 2u || src[1] == 0u) return count;
                src += 2u;
                len -= 2u;
            } else if ((c0 & 0xf0u) == 0xe0u) {
                if (len < 3u || src[1] == 0u || src[2] == 0u) return count;
                src += 3u;
                len -= 3u;
            } else {
                return count;
            }
            ++count;
        }
        return count;
    }
    case 2u:
        return len;
    case 3u: {
        while (len > 1u) {
            const uint8_t c0 = src[0];
            if (c0 == 0u || src[1] == 0u) break;
            const uint8_t t = (uint8_t)(c0 + 0x60u);
            if ((int8_t)c0 < 0 && t > 0x3fu) {
                src += 2u;
                len -= 2u;
            } else {
                src += 1u;
                len -= 1u;
            }
            ++count;
        }
        if (len != 0u) {
            const uint8_t c0 = src[0];
            const uint8_t t = (uint8_t)(c0 + 0x60u);
            const uint64_t add = (uint64_t)(((c0 >> 7) ^ 1u) | (t < 0x40u ? 1u : 0u));
            count += add;
        }
        return count;
    }
    case 4u: {
        while (len > 1u) {
            const uint8_t c0 = src[0];
            if (c0 == 0u || src[1] == 0u) break;
            if ((int8_t)c0 < 0) {
                src += 2u;
                len -= 2u;
            } else {
                src += 1u;
                len -= 1u;
            }
            ++count;
        }
        if (len != 0u) {
            count += (uint64_t)((src[0] >> 7) ^ 1u);
        }
        return count;
    }
    default:
        return 0u;
    }
}

static ABI uint64_t native_mb_to_wide_len(const void *src, uint64_t len, const void *enc_ptr) {
    atomic_fetch_add_explicit(&g_mb_to_wide_len_calls, 1u, memory_order_relaxed);
    return mb_to_wide_len_core((const uint8_t *)src, len, (const uint8_t *)enc_ptr);
}

static void native_mb_to_wide_len_rc(BbCpu *cpu) {
    BbGuestRegs *regs = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mb_to_wide_len_calls, 1u, memory_order_relaxed);
    regs->r[0] = mb_to_wide_len_core((const uint8_t *)(uintptr_t)regs->r[7],
                                     regs->r[6],
                                     (const uint8_t *)(uintptr_t)regs->r[2]);
    regs->rip = engine_pop_ret_rc(regs);
}

/* Match the recompiler's IEEE RCPPS / RSQRTPS and pairwise DPPS order.
 * Keep the multiply and subtract in the guest's reciprocal refinement separate. */
typedef float EngineVec4 __attribute__((vector_size(16)));

static inline EngineVec4 engine_vec4(const uint8_t *p) {
    EngineVec4 v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float fx_dot(EngineVec4 a, EngineVec4 b, int xyz) {
    EngineVec4 p = a * b;
    if (xyz) p[3] = 0.0f;
    return (p[0] + p[1]) + (p[2] + p[3]);
}

static inline float fx_recip(float x) {
    float r = 1.0f / x;
    return r * (2.0f - r * x);
}

/* CVTTPS2DQ followed by XOR with the ordered >= 2^31 mask. */
static inline int32_t fx_trunc(float x) {
    if (x >= 0x1p31f) return INT32_MAX;
    return x >= -0x1p31f ? (int32_t)x : INT32_MIN;
}

static inline uint32_t fx_color(EngineVec4 color) {
#if defined(__ARM_NEON)
    int32x4_t lanes = vbslq_s32(vceqq_f32(color, color), vcvtq_s32_f32(color),
                                 vdupq_n_s32(INT32_MIN));
    int16x4_t words = vqmovn_s32(vaddq_s32(lanes, vdupq_n_s32(127)));
    return vget_lane_u32(vreinterpret_u32_u8(vqmovun_s16(vcombine_s16(words, words))), 0);
#else
    uint32_t rgba = 0;
    for (int i = 0; i < 4; ++i) {
        int32_t c = (int32_t)((uint32_t)fx_trunc(color[i]) + 127u);
        rgba |= (uint32_t)(c < 0 ? 0 : c > 255 ? 255 : c) << (8 * i);
    }
    return rgba;
#endif
}

/* The packed values are part of a temporal filter. The two byte counters
 * advance independently, and most calls only update the signed accumulator. */
static uint64_t pack_fx_core(uint8_t *s, const uint8_t *src, const uint8_t *table,
                             const uint8_t *direction) {
    uint32_t phase = s[11];
    if (phase == 255) return 0;
    const uint8_t *cfg = table + 64u * engine_load_u16(src + 0x38);
    uint32_t tick = s[10] + 1u;
    const uint8_t limit = (uint8_t)(cfg[0x38] * 4u);
    uint32_t shift = 0;
    if (phase) {
        shift = (phase - 1u) >> 2;
        if (shift > cfg[0x38]) shift = cfg[0x38];
        shift &= 31u;
        EngineVec4 a = engine_vec4(src + 0x60);
        float aa = fx_dot(a, a, 1);
        uint32_t exponent = (engine_f32_bits(aa) >> 23) & 255u;
        if (aa > 0.0f) {
            EngineVec4 b = engine_vec4(direction);
            float bb = fx_dot(b, b, 1);
            a *= 1.0f / sqrtf(aa);
            b *= bb <= 0.0f ? 0.0f : 1.0f / sqrtf(bb);
            float scale = (float)(int32_t)(16u << shift);
            float dot = fx_dot(a, b, 1) * (1.0f / scale);
            int32_t sum = (int32_t)((uint32_t)fx_trunc(dot * 32767.0f + 0.5f)
                                    + (uint32_t)engine_load_i16(s + 8));
            engine_store_u16(s + 8, (uint16_t)(sum > 32767 ? 32767 : sum < -32768 ? -32768 : sum));
        }
        unsigned side = ((phase - 1) >> 1) & 1;
        uint32_t other = s[12 + (side ^ 1)];
        if (phase <= limit && (s[10] == (8u << shift) || exponent > s[12 + side]))
            s[12 + side] = (uint8_t)exponent;
        if (phase >= 3 && exponent > cfg[0x3c] && exponent > cfg[0x3b] + other)
            phase = 0;
    }
    if (!(tick & ((4u << shift) - 1))) {
        float scale = engine_load_f32(cfg + 0x30);
        float period = fx_recip(scale);
        float step = period * (1.0f / 1024.0f);
        EngineVec4 normal = engine_vec4(src) * (scale * 1024.0f);
        uint32_t old = engine_load_u32(s), packed = 0;
        EngineVec4 delta = {0};
        for (int i = 0; i < 3; ++i) {
            uint32_t q = (uint32_t)fx_trunc(normal[i]) & 1023u;
            packed |= q << (10 * i);
            float d = fabsf((float)((old >> (10 * i)) & 1023u) * step - (float)q * step);
            delta[i] = d < period * 0.5f ? d : period - d;
        }
        const float color_scale = fx_recip(1.1f) * 128.0f;
        const float color_step = fx_recip(128.0f) * 1.1f;
        int reset = fx_dot(delta, delta, 1) > engine_load_f32(cfg + 0x28);
        if (!reset) {
            EngineVec4 color = engine_vec4(src + 16) * color_scale;
            for (int i = 0; i < 4; ++i)
                delta[i] = ((int)s[4 + i] - 127) * color_step - (float)fx_trunc(color[i]) * color_step;
            reset = fx_dot(delta, delta, 0) > engine_load_f32(cfg + 0x2c);
        }
        if (!reset && !phase) {
            engine_store_u16(s + 8, 0);
            s[12] = s[13] = 0;
            tick = 0;
            phase = 1;
        } else if (reset || !(phase & 3)) {
            if (!reset) {
                int threshold = 32767 - ((32767 - engine_load_i16(cfg + 0x34)) >> shift);
                int score = engine_load_i16(s + 8);
                if (score > threshold) {
                    reset = phase == limit && (s[12] >= cfg[0x3a] || s[13] >= cfg[0x3a]);
                } else if (score < engine_load_i16(cfg + 0x36) ||
                           (s[12] < cfg[0x39] && s[13] < cfg[0x39])) {
                    phase = limit;
                }
            }
            engine_store_u32(s, packed);
            engine_store_u32(s + 4, fx_color(engine_vec4(src + 16) * color_scale));
            if (reset) {
                phase = 0;
            } else {
                tick = 0;
                s[12] = phase < limit ? 0 : s[13];
                engine_store_u16(s + 8, 0);
                ++phase;
            }
        } else {
            ++phase;
        }
        if (phase > 254) phase = 254;
    }
    s[10] = (uint8_t)tick;
    s[11] = (uint8_t)phase;
    return phase > 4u * cfg[0x38] ? UINT32_MAX : 0;
}

static ABI EngineVec4 native_eval_lut(const uint8_t *input, const uint8_t *obj) {
    const uint8_t *table = (const uint8_t *)(uintptr_t)engine_load_u64(obj + 8);
    int64_t n = engine_load_i32(table);
    EngineVec4 x = engine_vec4(input), lo, hi, a, b;
    for (int lane = 0; lane < 4; ++lane) {
        int64_t i = n;
        while (i > 1 && !(x[lane] >= engine_load_f32(table + 4 * i))) --i;
        lo[lane] = engine_load_f32(table + 4 * i);
        a[lane] = engine_load_f32(table + 4 * (n + i));
        hi[lane] = i == n ? x[lane] : engine_load_f32(table + 4 * (i + 1));
        b[lane] = i == n ? a[lane] : engine_load_f32(table + 4 * (n + i + 1));
    }
    EngineVec4 inv = 1.0f / (hi - lo);
#if defined(__ARM_NEON)
    uint32x4_t inf = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(inv), vdupq_n_u32(0x7fffffff)),
                                vdupq_n_u32(0x7f800000));
    inv = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(inv), inf));
#else
    for (int i = 0; i < 4; ++i) if (isinf(inv[i])) inv[i] = 0;
#endif
    return a + (b - a) * ((x - lo) * inv);
}

static void native_eval_lut_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    EngineVec4 result = native_eval_lut((const uint8_t *)r->r[7], (const uint8_t *)r->r[6]);
    memcpy((uint8_t *)cpu + BBCPU_OFF_V0_F0, &result, 16);
    memset((uint8_t *)cpu + BBCPU_OFF_V0_F0 + 16, 0, 16);
    r->rip = engine_pop_ret_rc(r);
}

/* DL encoding uses UTF-16 code units independently, including surrogates.
 * Only the wide entry points treat a zero length as a request to scan. */
static uint64_t wide_len_core(const uint16_t *src, uint64_t n, const uint8_t *enc) {
    if (!n) n = eng_utf16_len(src) + 1;
    uint8_t mode = *enc;
    if (mode == 2) return n;
    if (mode == 1 || mode > 4) return 0;
    uint64_t bytes = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint16_t c = src[i];
        ++bytes;
        if (!c) break;
        if (c <= 127 || (mode == 3 && (uint16_t)(c + 0x9f) < 0x3f)) continue;
        bytes += 1 + (mode == 0 && c > 0x7ff);
    }
    return bytes;
}

static uint64_t wide_mb_core(const uint8_t *enc, uint8_t *dst, uint64_t cap,
                             const uint16_t *src, uint64_t *len) {
    uint64_t n = *len, i = 0, out = 0;
    if (!n) *len = n = eng_utf16_len(src) + 1;
    if (*enc == 0) {
        for (; i < n && out < cap; ++i) {
            uint16_t c = src[i];
            if (c < 128) {
                dst[out++] = (uint8_t)c;
                continue;
            }
            if (cap - out < (c < 2048 ? 2u : 3u)) break;
            if (c < 2048) {
                dst[out++] = (uint8_t)(0xc0 | (c >> 6));
            } else {
                dst[out++] = (uint8_t)(0xe0 | (c >> 12));
                dst[out++] = (uint8_t)(0x80 | ((c >> 6) & 63));
            }
            dst[out++] = (uint8_t)(0x80 | (c & 63));
        }
    } else if (*enc == 2 || *enc == 3) {
        while (i < n && out < cap) {
            uint16_t c = src[i], code = c;
            if (c >= 128) {
                /* The loader relocates these page pointers to guest addresses. */
                if (!g_engine_image_base) break;
                const uint8_t *pages = (const uint8_t *)(g_engine_image_base + 0x535ca00);
                const uint8_t *page = (const uint8_t *)engine_load_u64(pages + 8 * (c >> 8));
                /* All 98 relocated pages are consecutive 512-byte arrays. */
                uintptr_t offset = (uintptr_t)page - (g_engine_image_base + 0x512e880);
                if (offset >= 98u * 512u || (offset & 511u)) break;
                code = engine_load_u16(page + 2 * (c & 255));
                if (!code) break;
            }
            ++i; /* A double-byte code with one free byte is still consumed. */
            if (code >= 256) {
                if (cap - out < 2) break;
                dst[out++] = (uint8_t)(code >> 8);
            }
            dst[out++] = (uint8_t)code;
            if (!c) break;
        }
    } else {
        return 0;
    }
    *len = i;
    return (uint64_t)(int64_t)(int32_t)out;
}

static uint64_t utf16_core(uint16_t *dst, uint64_t cap, const uint8_t *src, uint64_t *len) {
    uint64_t n = *len, i = 0, out = 0;
    while (i < n && out < cap) {
#if defined(__ARM_NEON)
        if (n - i >= 16 && cap - out >= 16 &&
            (uintptr_t)(dst + out) - (uintptr_t)(src + i) >= 16 &&
            (uintptr_t)(src + i) - (uintptr_t)(dst + out) >= 32) {
            uint8x16_t v = vld1q_u8(src + i);
            if (vmaxvq_u8(v) < 128) {
                vst1q_u16(dst + out, vmovl_u8(vget_low_u8(v)));
                vst1q_u16(dst + out + 8, vmovl_high_u8(v));
                i += 16;
                out += 16;
                continue;
            }
        }
#endif
        unsigned c = src[i];
        if (c < 128) {
            ++i;
        } else if ((c & 0xe0) == 0xc0 && n - i >= 2) {
            c = ((c & 31) << 6) | (src[i + 1] & 63);
            i += 2;
        } else if ((c & 0xf0) == 0xe0 && n - i >= 3) {
            c = ((c & 15) << 12) | ((src[i + 1] & 63) << 6) | (src[i + 2] & 63);
            i += 3;
        } else break;
        dst[out++] = (uint16_t)c;
    }
    *len = i;
    return out;
}

static uint64_t format_int_core(uint16_t *dst, uint64_t value, uint32_t radix, uint32_t flags) {
    if (radix < 2 || radix > 36) return 0;
    uint32_t out = 0;
    if (flags & 2) {
        if (value >> 63) {
            dst[out++] = '-';
            value = 0u - value;
        } else if (flags & 4) dst[out++] = '+';
    }
    const unsigned alpha = flags & 64 ? 'A' : 'a';
    if ((flags & 32) && (radix == 8 || radix == 16)) {
        dst[out++] = '0';
        if (radix == 16) dst[out++] = (uint16_t)(alpha + 23);
    }
    uint16_t digits[64];
    unsigned i = 64;
    do {
        unsigned d = (unsigned)(value % radix);
        digits[--i] = (uint16_t)(d < 10 ? '0' + d : alpha + d - 10);
        value /= radix;
    } while (value);
    memcpy(dst + out, digits + i, (64 - i) * sizeof(*dst));
    return out + 64 - i;
}

static uint64_t set_vectors_core(const uint8_t *cb, uint32_t slot, uint32_t count,
                                 const void *src) {
    uint64_t data = engine_load_u64(cb + 8);
    if (!data) return 0;
    uint64_t dst = data + 4ull * (slot << 2);
    runtime_guest_memcpy((void *)dst, src, (uint64_t)count << 4);
    return dst;
}

static inline uint8_t *engine_link(const uint8_t *p, size_t offset) {
    return (uint8_t *)(uintptr_t)engine_load_u64(p + offset);
}

extern BbCpu *bbcpu_current_cpu_if_any(void);

static uint64_t biheap_assert(BbCpu *cpu, unsigned line, unsigned message) {
    uint64_t base = g_engine_image_base;
    if (!cpu) cpu = bbcpu_current_cpu_if_any();
    if (cpu) bbcpu_rc_regs(cpu)->r[0] = 0; /* SysV variadic AL: no vector arguments. */
    return eng_call_abi3(cpu, base + 0x20b55b0, base + 0x493c8e8, line, base + message);
}

/* Both allocation lists share the same address-ordered ring. A non-null
 * free predecessor (+0x18) marks a free block, including the sentinel. */
static uint64_t biheap_free_core(BbCpu *cpu, uint8_t *heap, uint64_t ptr) {
    if (!ptr) return 0;
    if (ptr < engine_load_u64(heap + 0xa0) || ptr >= engine_load_u64(heap + 0xa8))
        biheap_assert(cpu, 0x3e6, 0x493c951);
    uint8_t *node = NULL, *prev = NULL;
    for (unsigned head = 0x90; head <= 0x98; head += 8) {
        prev = NULL;
        node = engine_link(heap, head);
        while (node && engine_load_u64(node) != ptr) {
            prev = node;
            node = engine_link(node, 0x20);
        }
        if (node) {
            if (!prev) engine_store_u64(heap + head, engine_load_u64(node + 0x20));
            break;
        }
    }
    if (!node) {
        if (!(uint8_t)eng_call_abi1(cpu, g_engine_image_base + 0x2088cf0, (uintptr_t)heap))
            biheap_assert(cpu, 0x41d, 0x493c985);
        return biheap_assert(cpu, 0x426, 0x493ca17);
    }
    engine_store_u64(heap + 0xb0, engine_load_u64(heap + 0xb0) - 1);
    uint8_t *sentinel = heap + 0x68;
    if (node == sentinel) biheap_assert(cpu, 0x30c, 0x493cae4);
    uint8_t *next = engine_link(node, 0x10);
    if (!next) {
        biheap_assert(cpu, 0x310, 0x493cb05);
        return 0;
    }
    engine_store_u64(heap + 0xb8, engine_load_u64(heap + 0xb8) +
                     engine_load_u64(next) - engine_load_u64(node));
    if (prev) engine_store_u64(prev + 0x20, engine_load_u64(node + 0x20));

    uintptr_t allocator = ((uintptr_t)heap + 7) & ~(uintptr_t)7;
    uintptr_t release = g_engine_image_base + 0x2084de0;
    while (next != sentinel && engine_link(next, 0x18)) {
        uint8_t *dead = next;
        next = engine_link(next, 0x10);
        eng_call_abi2(cpu, release, allocator, (uintptr_t)dead);
    }
    while ((prev = engine_link(node, 8)) != sentinel && engine_link(prev, 0x18)) {
        memset(node, 0, 0x28);
        eng_call_abi2(cpu, release, allocator, (uintptr_t)node);
        node = prev;
    }
    if (engine_link(node, 0x10) != next) {
        engine_store_u64(node + 0x10, (uintptr_t)next);
        engine_store_u64(next + 8, (uintptr_t)node);
    }
    while (!engine_link(next, 0x18)) next = engine_link(next, 0x10);
    while (!engine_link(prev, 0x18)) prev = engine_link(prev, 8);
    engine_store_u64(prev + 0x20, (uintptr_t)node);
    engine_store_u64(node + 0x20, (uintptr_t)next);
    engine_store_u64(node + 0x18, (uintptr_t)prev);
    engine_store_u64(next + 0x18, (uintptr_t)node);
    return (uintptr_t)next;
}

static const uint8_t *id_table(const uint8_t *slot) {
    const uint8_t *data = engine_link(slot, 8);
    return data && engine_load_u32(data + 0x18) ? engine_link(data, 0x20) : NULL;
}

static int contains_id(const uint8_t *vec, uint32_t id) {
    uintptr_t p = engine_load_u64(vec + 8), end = engine_load_u64(vec + 16);
#if defined(__ARM_NEON)
    uint32x4_t key = vdupq_n_u32(id);
    for (; end - p >= 16; p += 16)
        if (vmaxvq_u32(vceqq_u32(engine_load_u32x4((const uint8_t *)p), key))) return 1;
#endif
    for (; p != end; p += 4)
        if (engine_load_u32((const uint8_t *)p) == id) return 1;
    return 0;
}

static void collect_ids_core(BbCpu *cpu, const uint8_t *self, uint8_t *vec) {
    for (unsigned i = 0; i < 300; ++i) {
        const uint8_t *slot = engine_link(self, 0x968 + 8 * i);
        if (!slot) continue;
        const uint8_t *table = id_table(slot);
        int32_t count = table ? engine_load_i32(table + 4) : 0;
        for (int32_t j = 0; j < count; ++j) {
            table = id_table(slot);
            if (!table || (uint32_t)j >= engine_load_u32(table + 4)) continue;
            uint64_t base = engine_load_u64(table + 8);
            if (!base) continue;
            uintptr_t record = base + 16ull * j;
            uint32_t id = engine_load_u32((const uint8_t *)record);
            if (id != UINT32_MAX) id += 1000000u * i;
            if (!contains_id(vec, id))
                eng_call_abi2(cpu, g_engine_image_base + 0x12e85a0, (uintptr_t)vec, (uintptr_t)&id);
        }
    }
}

static void eval_events_core(BbCpu *cpu, uint8_t *self, uint64_t arg, uint8_t *ctx) {
    for (uint8_t *p = engine_link(self, 8); p; p = engine_link(p, 0x20))
        eng_call_abi3(cpu, engine_load_u64(engine_link(p, 0)), (uintptr_t)p, arg, (uintptr_t)ctx);

    for (uint8_t *p = engine_link(self, 8); p; p = engine_link(p, 0x20)) {
        if (engine_load_i32(self + 0x18) <= engine_load_i32(self + 0x1c)) continue;
        int group = (int8_t)p[8];
        if (!group) continue;
        uint32_t mask = 1u << ((group > 0 ? group - 1 : 15 - group) & 31);
        uint8_t *bits = engine_link(ctx, 0x20);
        uint32_t flags = engine_load_u32(bits);
        if (flags & mask) continue;
        /* Empty groups pass. Positive groups require all, negative any. */
        uint8_t *cond = engine_link(p, 0x10);
        int pass = 1;
        for (; cond; cond = engine_link(cond, 8)) {
            pass = cond[0x18] & 1 ? (cond[0x18] & 2) != 0 : cond[0x10] & 1;
            if (pass == (group < 0)) break;
        }
        if (pass) engine_store_u32(bits, flags | mask);
    }
}

static uint64_t find_chr_core(BbCpu *cpu, const uint8_t *self, int32_t id) {
    if (id < 0) return UINT32_MAX;
    uint32_t result = UINT32_MAX;
    int32_t groups = engine_load_i32(self + 0x90);
    for (int32_t i = 0; i < groups; ++i) {
        const uint8_t *obj = engine_link(self, 0x98 + 8ull * i);
        int32_t lo = 0, hi = (int32_t)(engine_load_u32(obj + 0xe0) - 1);
        result = UINT32_MAX;
        while (lo <= hi) {
            int32_t mid = (int32_t)((uint32_t)lo + (uint32_t)hi) >> 1;
            const uint8_t *entry = engine_link(obj, 0xe8) + 8ll * mid;
            int32_t key = engine_load_i32(entry);
            if (key < id) lo = mid + 1;
            else if (key > id) hi = mid - 1;
            else {
                result = engine_load_u32(entry + 4);
                if ((int32_t)result >= 0) return result;
                break;
            }
        }
    }
    /* The virtual lookup stops on a match but never assigns EBX. */
    int32_t count = engine_load_i32(self + 0x30);
    for (int32_t i = 0; i < count; ++i) {
        if (i >= engine_load_i32(self + 0x30)) continue;
        const uint8_t *chr = engine_link(engine_link(self, 0x38), 0x38ull * i);
        if (chr && (int32_t)eng_call_abi1(cpu, engine_load_u64(engine_link(chr, 0) + 0x470),
                                          (uintptr_t)chr) == id) break;
    }
    return result;
}

static ABI uint64_t native_pack_fx(uint8_t *state, const uint8_t *src, const uint8_t *table, const uint8_t *direction) {
    return pack_fx_core(state, src, table, direction);
}

static void native_pack_fx_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = pack_fx_core((uint8_t *)r->r[7], (const uint8_t *)r->r[6],
                           (const uint8_t *)r->r[2], (const uint8_t *)r->r[1]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_wide_len(const uint16_t *src, uint64_t n, const uint8_t *enc) {
    return wide_len_core(src, n, enc);
}

static void native_wide_len_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = wide_len_core((const uint16_t *)r->r[7], (uint64_t)r->r[6], (const uint8_t *)r->r[2]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_wide_mb(const uint8_t *enc, uint8_t *dst, uint64_t cap, const uint16_t *src, uint64_t *len) {
    return wide_mb_core(enc, dst, cap, src, len);
}

static void native_wide_mb_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = wide_mb_core((const uint8_t *)r->r[7], (uint8_t *)r->r[6], r->r[2],
                           (const uint16_t *)r->r[1], (uint64_t *)r->r[8]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_utf16(uint16_t *dst, uint64_t cap, const uint8_t *src, uint64_t *len) {
    return utf16_core(dst, cap, src, len);
}

static void native_utf16_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = utf16_core((uint16_t *)r->r[7], (uint64_t)r->r[6], (const uint8_t *)r->r[2], (uint64_t *)r->r[1]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_set_vectors(const uint8_t *cb, uint32_t slot, uint32_t count, const void *src) {
    return set_vectors_core(cb, slot, count, src);
}

static void native_set_vectors_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = set_vectors_core((const uint8_t *)r->r[7], (uint32_t)r->r[6], (uint32_t)r->r[2], (const void *)r->r[1]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_format_int(uint16_t *dst, uint64_t value, uint32_t radix, uint32_t flags) {
    return format_int_core(dst, value, radix, flags);
}

static void native_format_int_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = format_int_core((uint16_t *)r->r[7], (uint64_t)r->r[6], (uint32_t)r->r[2], (uint32_t)r->r[1]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_biheap_free(uint8_t *heap, uint64_t ptr) {
    return biheap_free_core(NULL, heap, ptr);
}

static void native_biheap_free_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    if (r->r[6]) r->r[0] = biheap_free_core(cpu, (uint8_t *)r->r[7], r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI void native_collect_ids(const uint8_t *self, uint8_t *vec) {
    collect_ids_core(NULL, self, vec);
}

static void native_collect_ids_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    collect_ids_core(cpu, (const uint8_t *)r->r[7], (uint8_t *)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

static ABI void native_eval_events(uint8_t *self, uint64_t arg, uint8_t *ctx) {
    eval_events_core(NULL, self, arg, ctx);
}

static void native_eval_events_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    uint8_t *self = (uint8_t *)r->r[7];
    if (engine_link(self, 8)) {
        eval_events_core(cpu, self, r->r[6], (uint8_t *)r->r[2]);
        r->r[0] = 0;
    }
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_find_chr(const uint8_t *self, int32_t id) {
    return find_chr_core(NULL, self, id);
}

static void native_find_chr_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = find_chr_core(cpu, (const uint8_t *)r->r[7], (int32_t)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

/* ---- DL::vsnwprintf (0x20e59f0, 2232 B) ---- */
typedef struct {
    int32_t gp_offset;
    int32_t fp_offset;
    uint8_t *overflow_arg_area;
    uint8_t *reg_save_area;
} EngSysVVaList;

static inline uint64_t vsnw_va_pop_gp(EngSysVVaList *ap) {
    const uint8_t *slot;
    if ((uint32_t)ap->gp_offset <= 40u) {
        slot = ap->reg_save_area + (int64_t)ap->gp_offset;
        ap->gp_offset += 8;
    } else {
        slot = ap->overflow_arg_area;
        ap->overflow_arg_area += 8;
    }
    return engine_load_u64(slot);
}

static inline void vsnw_emit_char(uint8_t *ctx, uint16_t ch) {
    engine_store_i32(ctx + 0x10u, engine_load_i32(ctx + 0x10u) - 1);
    uint64_t out = engine_load_u64(ctx + 0x08u);
    if (ctx[0x28u] == 0u) {
        engine_store_u16((uint8_t *)(uintptr_t)out, ch);
    }
    engine_store_u64(ctx + 0x08u, out + 2u);
}

/* Exact match to 0x20e6f00 (DL::emit_num_padded). */
static void vsnw_emit_num_padded(uint8_t *ctx, const uint16_t *s, int32_t len) {
    int32_t width = engine_load_i32(ctx + 0x1cu);
    int32_t prec = engine_load_i32(ctx + 0x20u);
    const uint32_t flags = engine_load_u32(ctx + 0x18u);
    if (s[0] == '0' && len == 1 && prec == 0) {
        len = (int32_t)((flags >> 8) & 1u);
    }
    const int32_t min_digits = prec >= len ? prec : len;
    const int32_t rem = engine_load_i32(ctx + 0x10u);
    if (rem < width || rem < min_digits) return;

    uint16_t sign = 0u;
    if (s[0] == '+' || s[0] == '-') {
        sign = s[0];
        ++s;
        --len;
        --width;
    } else if (flags & 0x08u) {
        sign = ' ';
        --width;
    }

    if (prec == -1 && (flags & 0x01u)) {
        prec = width;
    }
    const int32_t pad_base = prec >= len ? prec : len;
    int32_t pad_spaces = width - pad_base;
    if ((flags & 0x10u) == 0u) {
        if (pad_spaces > 0) {
            for (int32_t i = 0; i < pad_spaces; ++i) {
                vsnw_emit_char(ctx, ' ');
            }
        }
        pad_spaces = -1;
    }
    if (sign != 0u) {
        vsnw_emit_char(ctx, sign);
    }
    if (flags & 0x20u) {
        while (s[0] == '0' || s[0] == 'X' || s[0] == 'x') {
            vsnw_emit_char(ctx, *s++);
            --pad_spaces;
            --len;
            --prec;
        }
    }
    while (prec > len) {
        vsnw_emit_char(ctx, '0');
        --prec;
    }
    while (len > 0) {
        vsnw_emit_char(ctx, *s++);
        --len;
    }
    while (pad_spaces > 0) {
        vsnw_emit_char(ctx, ' ');
        --pad_spaces;
    }
}

/* Exact match to 0x20e70e0 (DL::fmt_int). */
static void vsnw_fmt_int(BbCpu *cpu, uint8_t *ctx, uint16_t spec, EngSysVVaList *ap) {
    uint32_t radix = 10u;
    uint32_t flags = engine_load_u32(ctx + 0x18u);
    switch (spec) {
        case 'b': flags &= ~0x08u; radix = 2u; break;
        case 'd':
        case 'i': flags |= 0x02u; break;
        case 'o': flags &= ~0x08u; radix = 8u; break;
        case 'u': flags &= ~0x08u; radix = 10u; break;
        case 'x': flags &= ~0x08u; radix = 16u; break;
        default: break;
    }
    engine_store_u32(ctx + 0x18u, flags);

    const uint16_t len_mod = engine_load_u16(ctx + 0x26u);
    uint64_t val;
    if (len_mod == 'l' || len_mod == 'L' || len_mod == 'I') {
        val = vsnw_va_pop_gp(ap);
    } else if (flags & 0x02u) {
        val = (uint64_t)(int64_t)(int32_t)vsnw_va_pop_gp(ap);
    } else {
        val = (uint64_t)(uint32_t)vsnw_va_pop_gp(ap);
    }

    if ((flags & 0x20u) && val == 0u) {
        flags &= ~0x20u;
        if (spec == 'o') flags |= 0x100u;
        engine_store_u32(ctx + 0x18u, flags);
    }

    uint16_t tmp[72];
    const int32_t len = (int32_t)format_int_core(tmp, val, radix, flags);
    if ((uint32_t)len >= 72u && cpu != NULL) {
        eng_call_abi3(cpu, g_engine_image_base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                      g_engine_image_base + 0x493df80ull, 0x1b9ull,
                      g_engine_image_base + 0x493dfddull);
    }
    if (len != 0) {
        vsnw_emit_num_padded(ctx, tmp, len);
    }
}

/* Exact match to 0x20e62b0 (DL::fmt_string_s). Only %hS formats narrow char*. */
static void vsnw_fmt_string_s(uint8_t *ctx, EngSysVVaList *ap) {
    const uint32_t flags = engine_load_u32(ctx + 0x18u);
    const uint16_t len_mod = engine_load_u16(ctx + 0x26u);
    const uint64_t ptr = vsnw_va_pop_gp(ap);
    if ((flags & 0x40u) && len_mod == 'h' && ptr != 0u) {
        const char *ns = (const char *)(uintptr_t)ptr;
        const int32_t slen = (int32_t)strlen(ns);
        const int32_t rem0 = engine_load_i32(ctx + 0x10u);
        const int32_t width0 = engine_load_i32(ctx + 0x1cu);
        const uint32_t prec = engine_load_u32(ctx + 0x20u);
        int32_t emit = (rem0 > slen) ? slen : (rem0 - 1);
        if ((uint32_t)emit > prec) emit = (int32_t)prec;
        if (rem0 < width0) return;

        int32_t width = width0;
        if ((flags & 0x10u) == 0u) {
            const uint16_t fill = (uint16_t)(((flags << 4) & 0x10u) | 0x20u);
            while (emit < width && engine_load_i32(ctx + 0x10u) > 0) {
                vsnw_emit_char(ctx, fill);
                --width;
            }
        }
        while (emit > 0 && engine_load_i32(ctx + 0x10u) > 0) {
            vsnw_emit_char(ctx, (uint16_t)(int16_t)(int8_t)*ns++);
            --emit;
            --width;
        }
        while (width > 0 && engine_load_i32(ctx + 0x10u) > 0) {
            vsnw_emit_char(ctx, ' ');
            --width;
        }
        return;
    }
    vsnprintf_wide_core(ctx, (const uint16_t *)(uintptr_t)ptr);
}

static inline uint16_t vsnw_ascii_lower(uint16_t ch, uint32_t *flags) {
    if (ch >= 'A' && ch <= 'Z') {
        *flags |= 0x40u;
        return (uint16_t)(ch + 32u);
    }
    return ch;
}

static int32_t vsnwprintf_core(BbCpu *cpu, uint16_t *dst, size_t max_chars,
                               const uint16_t *fmt, const void *caller_ap) {
    uint8_t ctx[0x30];
    memset(ctx, 0, sizeof(ctx));
    const int32_t initial_cap = (int32_t)max_chars;
    engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)fmt);
    engine_store_u64(ctx + 0x08u, (uint64_t)(uintptr_t)dst);
    engine_store_i32(ctx + 0x10u, initial_cap);
    engine_store_i32(ctx + 0x14u, initial_cap);
    ctx[0x28u] = (dst == NULL) ? 1u : 0u;

    EngSysVVaList ap;
    memcpy(&ap, caller_ap, sizeof(ap));

    for (;;) {
        const uint16_t *cur = (const uint16_t *)(uintptr_t)engine_load_u64(ctx + 0x00u);
        const int32_t rem0 = engine_load_i32(ctx + 0x10u);
        const int32_t slen = (int32_t)eng_utf16_len(cur);
        const int32_t limit = (rem0 <= slen) ? (rem0 - 1) : slen;
        int32_t copied = 0;

        uint16_t ch = *cur;
        while (ch != 0u && ch != '%') {
            if (limit - copied <= 0) goto finish;
            if (ctx[0x28u] == 0u) {
                uint64_t out = engine_load_u64(ctx + 0x08u);
                engine_store_u16((uint8_t *)(uintptr_t)out, ch);
                engine_store_u64(ctx + 0x08u, out + 2u);
            }
            ++cur;
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            ++copied;
            engine_store_i32(ctx + 0x10u, rem0 - copied);
            ch = *cur;
        }
        if (ch == 0u) goto finish;

        const int32_t rem_before_spec = rem0 - copied;
        ++cur;
        uint32_t flags = 0u;
        for (;;) {
            ch = *cur;
            if (ch == ' ') flags |= 0x08u;
            else if (ch == '#') flags |= 0x20u;
            else if (ch == '+') flags |= 0x04u;
            else if (ch == '-') flags |= 0x10u;
            else if (ch == '0') flags |= 0x01u;
            else break;
            ++cur;
        }
        engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
        engine_store_u32(ctx + 0x18u, flags);

        int32_t width = -1;
        if (*cur >= '0' && *cur <= '9') {
            width = 0;
            do {
                width = width * 10 + (int32_t)(*cur - '0');
                ++cur;
            } while (*cur >= '0' && *cur <= '9');
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
        } else if (*cur == '*') {
            ++cur;
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            width = (int32_t)vsnw_va_pop_gp(&ap);
            if (width < 0) {
                width = -width;
                flags |= 0x10u;
                engine_store_u32(ctx + 0x18u, flags);
            }
        }
        engine_store_i32(ctx + 0x1cu, width);

        int32_t prec = -1;
        if (*cur == '.') {
            ++cur;
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            if (*cur >= '0' && *cur <= '9') {
                prec = 0;
                do {
                    prec = prec * 10 + (int32_t)(*cur - '0');
                    ++cur;
                } while (*cur >= '0' && *cur <= '9');
                engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            } else if (*cur == '*') {
                ++cur;
                engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
                prec = (int32_t)vsnw_va_pop_gp(&ap);
            }
            if (prec < 0) prec = 0;
        }
        engine_store_i32(ctx + 0x20u, prec);

        uint16_t len_mod = 0u;
        const uint16_t lm = *cur;
        if (lm == 'L' || lm == 'h' || lm == 'l' || lm == 'w') {
            len_mod = lm;
            ++cur;
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
        } else if (lm == 'I') {
            if (cur[1] == '6' && cur[2] == '4') {
                len_mod = 'I';
                cur += 3;
                engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            }
        } else if (lm == 'Z') {
            len_mod = 'Z';
            const uint16_t nx = cur[1];
            if (nx == 'X' || nx == 'b' || nx == 'd' || nx == 'i' ||
                nx == 'o' || nx == 'u' || nx == 'x') {
                ++cur;
                engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
            }
        }
        if (*cur == 'l') {
            len_mod = 'L';
            ++cur;
            engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
        }
        engine_store_u16(ctx + 0x26u, len_mod);

        if (rem_before_spec < width) goto finish;

        const uint16_t raw_spec = *cur++;
        engine_store_u64(ctx + 0x00u, (uint64_t)(uintptr_t)cur);
        const uint16_t spec = vsnw_ascii_lower(raw_spec, &flags);
        engine_store_u32(ctx + 0x18u, flags);
        engine_store_u16(ctx + 0x24u, spec);
        if (spec == 0u) goto finish;

        switch (spec) {
            case 'b':
            case 'd':
            case 'i':
            case 'o':
            case 'u':
            case 'x':
                vsnw_fmt_int(cpu, ctx, spec, &ap);
                break;
            case 'e':
            case 'f':
            case 'g':
                if (cpu != NULL) {
                    eng_call_abi3(cpu, g_engine_image_base + 0x20e6450ull,
                                  (uintptr_t)ctx, (uint64_t)spec, (uintptr_t)&ap);
                }
                break;
            case 's':
                vsnw_fmt_string_s(ctx, &ap);
                break;
            case 'c': {
                const uint16_t cval = (uint16_t)vsnw_va_pop_gp(&ap);
                const int32_t w = width < 0 ? 1 : width;
                if (rem_before_spec < w) break;
                if ((flags & 0x10u) == 0u) {
                    const uint16_t fill = (uint16_t)(((flags << 4) & 0x10u) | 0x20u);
                    for (int32_t i = 1; i < w; ++i) vsnw_emit_char(ctx, fill);
                    vsnw_emit_char(ctx, cval);
                } else {
                    vsnw_emit_char(ctx, cval);
                    for (int32_t i = 1; i < w; ++i) vsnw_emit_char(ctx, ' ');
                }
                break;
            }
            case 'n': {
                const uint64_t ptr = vsnw_va_pop_gp(&ap);
                const int32_t written = initial_cap - rem_before_spec;
                if (len_mod == 'l') {
                    engine_store_u64((uint8_t *)(uintptr_t)ptr, (uint64_t)(int64_t)written);
                } else {
                    engine_store_i32((uint8_t *)(uintptr_t)ptr, written);
                }
                break;
            }
            case 'p': {
                if (width == -1) {
                    engine_store_i32(ctx + 0x1cu, 16);
                    engine_store_u32(ctx + 0x18u, flags | 0x01u);
                }
                const uint64_t ptr = vsnw_va_pop_gp(&ap);
                uint16_t tmp[32];
                const int32_t len = (int32_t)format_int_core(
                    tmp, ptr, 16u, engine_load_u32(ctx + 0x18u));
                if ((uint32_t)len >= 32u && cpu != NULL) {
                    eng_call_abi3(cpu, g_engine_image_base + ENG_EVENT_FLAG_ASSERT_OFFSET,
                                  g_engine_image_base + 0x493df80ull, 0x38eull,
                                  g_engine_image_base + 0x493dfddull);
                }
                if (len != 0) vsnw_emit_num_padded(ctx, tmp, len);
                break;
            }
            default: {
                if (rem_before_spec > 0) {
                    vsnw_emit_char(ctx, raw_spec);
                }
                break;
            }
        }
    }

finish: {
    int32_t rem = engine_load_i32(ctx + 0x10u);
    if (rem > 0) {
        if (ctx[0x28u] == 0u) {
            uint64_t out = engine_load_u64(ctx + 0x08u);
            engine_store_u16((uint8_t *)(uintptr_t)out, 0u);
            engine_store_u64(ctx + 0x08u, out + 2u);
        }
        --rem;
        engine_store_i32(ctx + 0x10u, rem);
    }
    return (int32_t)((uint32_t)initial_cap + ~(uint32_t)rem);
}
}

static ABI int32_t native_vsnwprintf(uint16_t *dst, size_t max_chars,
                                     const uint16_t *fmt, const void *ap) {
    return vsnwprintf_core(NULL, dst, max_chars, fmt, ap);
}

static void native_vsnwprintf_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    const int32_t ret = vsnwprintf_core(cpu, (uint16_t *)(uintptr_t)r->r[7],
                                        (size_t)r->r[6],
                                        (const uint16_t *)(uintptr_t)r->r[2],
                                        (const void *)(uintptr_t)r->r[1]);
    r->r[0] = (uint64_t)(uint32_t)ret;
    r->rip = engine_pop_ret_rc(r);
}

/* ---- GXDrawContext::commitPendingState (0x219fcf0, 7286 B, pure leaf) ---- */
static inline void gx_or_bits_128(uint8_t *ctx, size_t off, uint32_t lo, uint32_t hi) {
    if (lo < 64u) {
        const uint32_t end_lo = hi < 64u ? hi : 64u;
        const uint32_t n = end_lo - lo;
        const uint64_t m = (n >= 64u ? ~0ull : ((1ull << n) - 1ull)) << lo;
        engine_store_u64(ctx + off, engine_load_u64(ctx + off) | m);
    }
    if (hi > 64u) {
        const uint32_t start_hi = lo > 64u ? lo - 64u : 0u;
        const uint32_t n = (hi - 64u) - start_hi;
        const uint64_t m = (n >= 64u ? ~0ull : ((1ull << n) - 1ull)) << start_hi;
        engine_store_u64(ctx + off + 8u, engine_load_u64(ctx + off + 8u) | m);
    }
}

static inline void gx_or_bits_64_shifted(uint8_t *ctx, size_t off, uint32_t lo,
                                         uint32_t hi, uint32_t shift) {
    const uint32_t n = hi - lo;
    const uint64_t m = (n >= 64u ? ~0ull : ((1ull << n) - 1ull)) << ((lo + shift) & 63u);
    engine_store_u64(ctx + off, engine_load_u64(ctx + off) | m);
}

static inline void gx_mark_cb_bound(uint8_t *cb, uint32_t slot, uint32_t stage_flag) {
    const uint64_t want = (slot < 64u ? (1ull << slot) : 0ull) | (uint64_t)stage_flag;
    const uint32_t want_lo = (uint32_t)want;
    const uint32_t want_hi = (uint32_t)(want >> 32);
    const uint32_t cur_lo = engine_load_u32(cb + 0x44u);
    const uint32_t cur_hi = want_hi != 0u ? engine_load_u32(cb + 0x48u) : 0u;
    if ((cur_lo & want_lo) != want_lo || (cur_hi & want_hi) != want_hi) {
        if (want_hi != 0u) {
            __atomic_fetch_or((uint32_t *)(cb + 0x48u), want_hi, __ATOMIC_SEQ_CST);
        }
        if (want_lo != 0u) {
            __atomic_fetch_or((uint32_t *)(cb + 0x44u), want_lo, __ATOMIC_SEQ_CST);
        }
    }
}

static inline void gx_flush_stage_cb(uint8_t *self, uint8_t *ctx, size_t range_off,
                                     size_t mask_off, size_t src_off, size_t dst_off,
                                     size_t dirty_off, uint32_t cb_flag) {
    uint32_t cur = engine_load_u32(self + range_off);
    const uint32_t hi = engine_load_u32(self + range_off + 4u);
    if (cur < hi) {
        const uint64_t mask = engine_load_u64(self + mask_off);
        const uint64_t hi_mask = hi >= 64u ? ~0ull : ((1ull << hi) - 1ull);
        while (cur < hi) {
            const uint64_t after_cur = (cur + 1u) >= 64u
                ? 0ull : (~mask & hi_mask & (~0ull << (cur + 1u)));
            const uint32_t end = after_cur ? (uint32_t)__builtin_ctzll(after_cur) : hi;
            gx_or_bits_64_shifted(ctx, dirty_off, cur, end, 16u);
            for (uint32_t i = cur; i < end; ++i) {
                uint8_t *cb = (uint8_t *)(uintptr_t)engine_load_u64(self + src_off + (size_t)i * 8u);
                if (cb != NULL) gx_mark_cb_bound(cb, i, cb_flag);
            }
            memcpy(ctx + dst_off + (size_t)cur * 8u,
                   self + src_off + (size_t)cur * 8u,
                   (size_t)(end - cur) * 8u);
            const uint64_t next_bits = (end + 1u) >= 64u
                ? 0ull : (mask & hi_mask & (~0ull << (end + 1u)));
            cur = next_bits ? (uint32_t)__builtin_ctzll(next_bits) : hi;
        }
    }
    engine_store_u64(self + range_off, 14ull);
}

static inline void gx_flush_stage_u64(uint8_t *self, uint8_t *ctx, size_t range_off,
                                      size_t mask_off, size_t src_off, size_t dst_off,
                                      size_t dirty_off, int is_128, uint32_t reset_val) {
    uint32_t cur = engine_load_u32(self + range_off);
    const uint32_t hi = engine_load_u32(self + range_off + 4u);
    if (cur < hi) {
        const uint64_t mask = engine_load_u64(self + mask_off);
        const uint64_t hi_mask = hi >= 64u ? ~0ull : ((1ull << hi) - 1ull);
        while (cur < hi) {
            const uint64_t after_cur = (cur + 1u) >= 64u
                ? 0ull : (~mask & hi_mask & (~0ull << (cur + 1u)));
            const uint32_t end = after_cur ? (uint32_t)__builtin_ctzll(after_cur) : hi;
            if (is_128) {
                gx_or_bits_128(ctx, dirty_off, cur, end);
            } else {
                gx_or_bits_64_shifted(ctx, dirty_off, cur, end, 0u);
            }
            memcpy(ctx + dst_off + (size_t)cur * 8u,
                   self + src_off + (size_t)cur * 8u,
                   (size_t)(end - cur) * 8u);
            const uint64_t next_bits = (end + 1u) >= 64u
                ? 0ull : (mask & hi_mask & (~0ull << (end + 1u)));
            cur = next_bits ? (uint32_t)__builtin_ctzll(next_bits) : hi;
        }
    }
    engine_store_u64(self + range_off, (uint64_t)reset_val);
}

static inline void gx_inline_update_default_vp(uint8_t *self, uint8_t *ctx) {
    uint32_t shift = 0u;
    const uint8_t *surf = NULL;
    uint8_t *rt = (uint8_t *)(uintptr_t)engine_load_u64(self + 0x18u);
    if (rt != NULL) {
        surf = (const uint8_t *)(uintptr_t)engine_load_u64(rt + 0x08u);
        shift = engine_load_u32(rt + 0x44u);
    } else {
        uint8_t *ds = (uint8_t *)(uintptr_t)engine_load_u64(self + 0x58u);
        if (ds == NULL) return;
        surf = (const uint8_t *)(uintptr_t)engine_load_u64(ds + 0x08u);
        shift = engine_load_u32(ds + 0x50u);
    }
    float dims[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (surf[0x38u] == 3u) {
        const uint32_t w = (uint32_t)engine_load_u16(surf + 0x44u) >> (shift & 31u);
        const uint32_t h = (uint32_t)engine_load_u16(surf + 0x46u) >> (shift & 31u);
        dims[2] = (float)w;
        dims[3] = (float)h;
    }
    uint32_t nv = engine_load_u32(self + 0xc8u);
    if (nv <= 1u) nv = 1u;
    engine_store_u32(self + 0xc8u, nv);
    memcpy(self + 0xccu, dims, 16u);
    engine_store_u64(self + 0xdcu, 0x3f80000000000000ull);
    engine_store_u32(ctx + 0xb550u, engine_load_u32(ctx + 0xb550u) | 1u);
    engine_store_u32(ctx + 0xbbf8u, 1u);
    memcpy(ctx + 0xb978u, dims, 16u);
    engine_store_u64(ctx + 0xb988u, 0x3f80000000000000ull);
}

static void gx_commit_pending_state_core(uint8_t *self) {
    uint8_t *ctx = (uint8_t *)(uintptr_t)engine_load_u64(self + 0x08u);
    uint64_t dirty = engine_load_u64(self + 0x1670u);

    if (dirty & 0x02ull) {
        const uint32_t nrt = engine_load_u32(self + 0x10u);
        const uint64_t ds = engine_load_u64(self + 0x58u);
        const uint32_t uav_start = engine_load_u32(self + 0x60u);
        const uint32_t uav_count = engine_load_u32(self + 0x64u);
        ctx[0xb656u] = (uint8_t)nrt;
        if (nrt != 0u) memcpy(ctx + 0xbc10u, self + 0x18u, (size_t)nrt * 8u);
        engine_store_u64(ctx + 0xbc50u, ds);
        if (uav_count != 0u) {
            memcpy(ctx + 0xbc58u + (size_t)uav_start * 8u,
                   self + 0x68u + (size_t)uav_start * 8u,
                   (size_t)uav_count * 8u);
        }
    } else if (dirty & 0x01ull) {
        const uint32_t nrt = engine_load_u32(self + 0x10u);
        const uint64_t ds = engine_load_u64(self + 0x58u);
        ctx[0xb656u] = (uint8_t)nrt;
        if (nrt != 0u) memcpy(ctx + 0xbc10u, self + 0x18u, (size_t)nrt * 8u);
        engine_store_u64(ctx + 0xbc50u, ds);
        ctx[0xbcb5u] = (uint8_t)nrt;
    }

    if (dirty & 0x04ull) {
        uint32_t nv = engine_load_u32(self + 0xc8u);
        if (nv == 0u) {
            gx_inline_update_default_vp(self, ctx);
            nv = engine_load_u32(self + 0xc8u);
        }
        const uint32_t mask = (nv >= 32u ? 0xffffffffu : ((1u << nv) - 1u));
        engine_store_u32(ctx + 0xb550u, engine_load_u32(ctx + 0xb550u) | mask);
        engine_store_u32(ctx + 0xbbf8u, nv);
        if (nv != 0u) memcpy(ctx + 0xb978u, self + 0xccu, (size_t)nv * 24u);
    }

    if (dirty & 0x08ull) {
        uint32_t ns = engine_load_u32(self + 0x18cu);
        if (ns == 0u) {
            uint8_t *rt = (uint8_t *)(uintptr_t)engine_load_u64(self + 0x18u);
            if (rt != NULL) {
                uint8_t sc[16] = {0};
                const uint8_t *surf = (const uint8_t *)(uintptr_t)engine_load_u64(rt + 0x08u);
                if (surf[0x38u] == 3u) {
                    const uint32_t w = (uint32_t)engine_load_u16(surf + 0x44u);
                    const uint32_t h = (uint32_t)engine_load_u16(surf + 0x46u);
                    engine_store_u32(sc + 8u, w);
                    engine_store_u32(sc + 12u, h);
                }
                engine_store_u32(self + 0x18cu, 1u);
                memcpy(self + 0x190u, sc, 16u);
                engine_store_u32(ctx + 0xb554u, engine_load_u32(ctx + 0xb554u) | 1u);
                engine_store_u32(ctx + 0xbbfcu, 1u);
                memcpy(ctx + 0xbaf8u, sc, 16u);
                ns = 1u;
            }
        }
        const uint32_t mask = (ns >= 32u ? 0xffffffffu : ((1u << ns) - 1u));
        engine_store_u32(ctx + 0xb554u, engine_load_u32(ctx + 0xb554u) | mask);
        engine_store_u32(ctx + 0xbbfcu, ns);
        if (ns != 0u) memcpy(ctx + 0xbaf8u, self + 0x190u, (size_t)ns * 16u);
    }

    if (dirty & (1ull << 32)) {
        const uint32_t nvb = engine_load_u32(self + 0x250u);
        if (nvb != 0u) memcpy(ctx + 0x2920u, self + 0x240u, (size_t)nvb * 4u);
        const uint64_t vb_mask = (0x0010000000000000ull << (nvb & 63u)) + 0xfff0000000000000ull;
        engine_store_u64(ctx + 0x1338u, engine_load_u64(ctx + 0x1338u) | vb_mask);
        if (nvb != 0u) memcpy(ctx + 0xb950u, self + 0x220u, (size_t)nvb * 8u);
    }

    if (dirty & 0x10ull) {
        engine_store_u64(ctx + 0xbc08u, engine_load_u64(self + 0x210u));
        ctx[0xbcb4u] = self[0x218u];
        dirty &= ~0x10ull;
        engine_store_u64(self + 0x1670u, dirty);
    }
    if (dirty & 0x40ull) {
        engine_store_u64(ctx + 0xbc00u, engine_load_u64(self + 0x480u));
        memcpy(ctx + 0xbc98u, self + 0x488u, 16u);
        engine_store_u32(ctx + 0xbcb0u, engine_load_u32(self + 0x498u));
        dirty &= ~0x40ull;
        engine_store_u64(self + 0x1670u, dirty);
    }
    if (dirty & 0x20ull) {
        engine_store_u64(ctx + 0xb970u, engine_load_u64(self + 0x258u));
        dirty &= ~0x20ull;
        engine_store_u64(self + 0x1670u, dirty);
    }

    /* Vertex stage (bits 9, 8, 7, 10) */
    if (dirty & 0x200ull) {
        gx_flush_stage_u64(self, ctx, 0x778u, 0x16a0u, 0x6f8u, 0xbcc8u, 0x78u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x100ull) {
        gx_flush_stage_cb(self, ctx, 0x6f0u, 0x1698u, 0x680u, 0xc148u, 0x78u, 0x10000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x80ull) {
        gx_flush_stage_u64(self, ctx, 0x678u, 0x1690u, 0x4a0u, 0xbd48u, 0x68u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x400ull) {
        engine_store_u64(ctx + 0xc1b8u, engine_load_u64(self + 0x780u));
        dirty = engine_load_u64(self + 0x1670u);
    }

    /* Pixel stage (bits 13, 12, 11, 14) */
    if (dirty & 0x2000ull) {
        gx_flush_stage_u64(self, ctx, 0xa60u, 0x16b8u, 0x9e0u, 0xd0a8u, 0x1978u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x1000ull) {
        gx_flush_stage_cb(self, ctx, 0x9d8u, 0x16b0u, 0x968u, 0xd528u, 0x1978u, 0x100000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x800ull) {
        gx_flush_stage_u64(self, ctx, 0x960u, 0x16a8u, 0x788u, 0xd128u, 0x1968u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x4000ull) {
        engine_store_u64(ctx + 0xd598u, engine_load_u64(self + 0xa68u));
        dirty = engine_load_u64(self + 0x1670u);
    }

    /* Hull stage (bits 17, 16, 15, 18) */
    if (dirty & 0x20000ull) {
        gx_flush_stage_u64(self, ctx, 0xd48u, 0x16d0u, 0xcc8u, 0xcbb0u, 0x1338u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x10000ull) {
        gx_flush_stage_cb(self, ctx, 0xcc0u, 0x16c8u, 0xc50u, 0xd030u, 0x1338u, 0x80000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x8000ull) {
        gx_flush_stage_u64(self, ctx, 0xc48u, 0x16c0u, 0xa70u, 0xcc30u, 0x1328u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x40000ull) {
        engine_store_u64(ctx + 0xd0a0u, engine_load_u64(self + 0xd50u));
        dirty = engine_load_u64(self + 0x1670u);
    }

    /* Domain stage (bits 21, 20, 19, 22) */
    if (dirty & 0x200000ull) {
        gx_flush_stage_u64(self, ctx, 0x1030u, 0x16e8u, 0xfb0u, 0xc6b8u, 0xcf8u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x100000ull) {
        gx_flush_stage_cb(self, ctx, 0xfa8u, 0x16e0u, 0xf38u, 0xcb38u, 0xcf8u, 0x40000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x80000ull) {
        gx_flush_stage_u64(self, ctx, 0xf30u, 0x16d8u, 0xd58u, 0xc738u, 0xce8u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x400000ull) {
        engine_store_u64(ctx + 0xcba8u, engine_load_u64(self + 0x1038u));
        dirty = engine_load_u64(self + 0x1670u);
    }

    /* Geometry stage (bits 25, 24, 23, 26) */
    if (dirty & 0x2000000ull) {
        gx_flush_stage_u64(self, ctx, 0x1318u, 0x1700u, 0x1298u, 0xc1c0u, 0x6b8u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x1000000ull) {
        gx_flush_stage_cb(self, ctx, 0x1290u, 0x16f8u, 0x1220u, 0xc640u, 0x6b8u, 0x20000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x800000ull) {
        gx_flush_stage_u64(self, ctx, 0x1218u, 0x16f0u, 0x1040u, 0xc240u, 0x6a8u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x4000000ull) {
        engine_store_u64(ctx + 0xc6b0u, engine_load_u64(self + 0x1320u));
        dirty = engine_load_u64(self + 0x1670u);
    }

    /* Compute stage (bits 29, 28, 27, 30, 31) */
    if (dirty & 0x20000000ull) {
        gx_flush_stage_u64(self, ctx, 0x1600u, 0x1718u, 0x1580u, 0xd5a0u, 0x1fb8u, 0, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x10000000ull) {
        gx_flush_stage_cb(self, ctx, 0x1578u, 0x1710u, 0x1508u, 0xda20u, 0x1fb8u, 0x200000u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x8000000ull) {
        gx_flush_stage_u64(self, ctx, 0x1500u, 0x1708u, 0x1328u, 0xd620u, 0x1fa8u, 1, 0x3bu);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x40000000ull) {
        engine_store_u64(ctx + 0xda90u, engine_load_u64(self + 0x1608u));
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & 0x80000000ull) {
        uint32_t cur = engine_load_u32(self + 0x1688u);
        const uint32_t hi = engine_load_u32(self + 0x168cu);
        if (cur < hi) {
            const uint64_t mask = engine_load_u64(self + 0x1720u);
            const uint64_t hi_mask = hi >= 64u ? ~0ull : ((1ull << hi) - 1ull);
            while (cur < hi) {
                const uint64_t after_cur = (cur + 1u) >= 64u
                    ? 0ull : (~mask & hi_mask & (~0ull << (cur + 1u)));
                const uint32_t end = after_cur ? (uint32_t)__builtin_ctzll(after_cur) : hi;
                gx_or_bits_64_shifted(ctx, 0x1fb8u, cur, end, 0x24u);
                memcpy(ctx + 0x1fd0u + (size_t)cur * 4u,
                       self + 0x1650u + (size_t)cur * 4u,
                       (size_t)(end - cur) * 4u);
                memcpy(ctx + 0xda98u + (size_t)cur * 8u,
                       self + 0x1610u + (size_t)cur * 8u,
                       (size_t)(end - cur) * 8u);
                const uint64_t next_bits = (end + 1u) >= 64u
                    ? 0ull : (mask & hi_mask & (~0ull << (end + 1u)));
                cur = next_bits ? (uint32_t)__builtin_ctzll(next_bits) : hi;
            }
        }
        engine_store_u64(self + 0x1688u, 8ull);
        dirty = engine_load_u64(self + 0x1670u);
    }

    if (dirty & (1ull << 36)) {
        engine_store_u64(ctx + 0xb730u, engine_load_u64(self + 0x260u));
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & (1ull << 35)) {
        engine_store_u32(ctx + 0xb738u, engine_load_u32(self + 0x268u));
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & (1ull << 33)) {
        memcpy(ctx + 0xb740u, self + 0x270u, 16u);
        dirty = engine_load_u64(self + 0x1670u);
    }
    if (dirty & (1ull << 34)) {
        uint32_t cur = engine_load_u32(self + 0x1680u);
        const uint32_t hi = engine_load_u32(self + 0x1684u);
        if (cur < hi) {
            const uint64_t mask = engine_load_u64(self + 0x1678u);
            const uint64_t hi_mask = hi >= 64u ? ~0ull : ((1ull << hi) - 1ull);
            while (cur < hi) {
                const uint64_t after_cur = (cur + 1u) >= 64u
                    ? 0ull : (~mask & hi_mask & (~0ull << (cur + 1u)));
                const uint32_t end = after_cur ? (uint32_t)__builtin_ctzll(after_cur) : hi;
                const uint32_t n = end - cur;
                const uint32_t m = (n >= 32u ? 0xffffffffu : ((1u << n) - 1u)) << (cur & 31u);
                engine_store_u32(ctx + 0x25f0u, engine_load_u32(ctx + 0x25f0u) | m);
                memcpy(ctx + 0xb750u + (size_t)cur * 8u,
                       self + 0x280u + (size_t)cur * 8u,
                       (size_t)n * 8u);
                memcpy(ctx + 0xb850u + (size_t)cur * 4u,
                       self + 0x380u + (size_t)cur * 4u,
                       (size_t)n * 4u);
                memcpy(ctx + 0xb8d0u + (size_t)cur * 4u,
                       self + 0x400u + (size_t)cur * 4u,
                       (size_t)n * 4u);
                const uint64_t next_bits = (end + 1u) >= 64u
                    ? 0ull : (mask & hi_mask & (~0ull << (end + 1u)));
                cur = next_bits ? (uint32_t)__builtin_ctzll(next_bits) : hi;
            }
        }
    }

    memset(self + 0x1670u, 0, 0xb8u);
    engine_store_u32(self + 0x1680u, 14u);
    engine_store_u32(self + 0x1684u, 0u);
    engine_store_u64(self + 0x1688u, 8ull);
}

static ABI void native_gx_commit_pending_state(uint8_t *self) {
    gx_commit_pending_state_core(self);
}

static void native_gx_commit_pending_state_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    gx_commit_pending_state_core((uint8_t *)(uintptr_t)r->r[7]);
    r->rip = engine_pop_ret_rc(r);
}

/* ---- Scaleform bitstream readers: 0x401f0 (412 B) & 0x3ec10 (196 B) ---- */
static uint32_t scaleform_read_bits_core(uint8_t *self, uint32_t count) {
    const uint32_t bit_pos = engine_load_u32(self + 0x18u);
    const uint32_t mask = (1u << ((8u - bit_pos) & 31u)) - 1u;
    const uint32_t total = bit_pos + count;
    const uint8_t *data = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x00u);
    uint64_t pos = engine_load_u64(self + 0x10u);

    uint32_t out = 0u;
    if (count == 0u || count > 32u) {
        engine_store_u64(self + 0x10u, pos + 1u);
        engine_store_u32(self + 0x18u, 0u);
        return 0u;
    }

    uint32_t bytes_used = 0u;
    if (count <= 8u) {
        out = (uint32_t)data[pos] & mask;
        if (total <= 8u) {
            bytes_used = 1u;
        } else {
            out = (out << 8) | (uint32_t)data[pos + 1u];
            pos += 1u;
            bytes_used = 2u;
        }
    } else if (count <= 16u) {
        const uint32_t b0 = (uint32_t)data[pos] & mask;
        if (total <= 16u) {
            out = (b0 << 8) | (uint32_t)data[pos + 1u];
            pos += 1u;
            bytes_used = 2u;
        } else {
            out = (b0 << 16) | ((uint32_t)data[pos + 1u] << 8) | (uint32_t)data[pos + 2u];
            pos += 2u;
            bytes_used = 3u;
        }
    } else if (count <= 24u) {
        const uint32_t b0 = (uint32_t)data[pos] & mask;
        if (total <= 24u) {
            out = (b0 << 16) | ((uint32_t)data[pos + 1u] << 8) | (uint32_t)data[pos + 2u];
            pos += 2u;
            bytes_used = 3u;
        } else {
            out = (b0 << 24) | ((uint32_t)data[pos + 1u] << 16) |
                  ((uint32_t)data[pos + 2u] << 8) | (uint32_t)data[pos + 3u];
            pos += 3u;
            bytes_used = 4u;
        }
    } else {
        out = (((uint32_t)data[pos] & mask) << 24) |
              ((uint32_t)data[pos + 1u] << 16) |
              ((uint32_t)data[pos + 2u] << 8) |
              (uint32_t)data[pos + 3u];
        if (total > 32u) {
            const uint32_t rem_bits = total - 32u;
            out = (out << (rem_bits & 31u)) |
                  ((uint32_t)data[pos + 4u] >> ((40u - total) & 31u));
            engine_store_u64(self + 0x10u, pos + 4u);
            engine_store_u32(self + 0x18u, rem_bits);
            return out;
        }
        pos += 3u;
        bytes_used = 4u;
    }

    const uint32_t rem_shift = (bytes_used * 8u) - total;
    if (rem_shift == 0u) {
        engine_store_u64(self + 0x10u, pos + 1u);
        engine_store_u32(self + 0x18u, 0u);
    } else {
        engine_store_u64(self + 0x10u, pos);
        out >>= (rem_shift & 31u);
        engine_store_u32(self + 0x18u, 8u - rem_shift);
    }
    return out;
}

static ABI uint32_t native_sf_read_bits(uint8_t *self, uint32_t count) {
    return scaleform_read_bits_core(self, count);
}

static void native_sf_read_bits_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = (uint64_t)scaleform_read_bits_core((uint8_t *)(uintptr_t)r->r[7], (uint32_t)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

static uint32_t scaleform_read_uint_core(BbCpu *cpu, uint8_t *self, int32_t nbits) {
    uint32_t out = 0u;
    while (nbits > 0) {
        uint8_t avail = self[0x29u];
        if (avail == 0u) {
            int32_t pos = engine_load_i32(self + 0x4cu);
            const int32_t end = engine_load_i32(self + 0x50u);
            if (end - pos <= 0) {
                if (cpu != NULL) {
                    eng_call_abi2(cpu, g_engine_image_base + 0x3ed90ull, (uintptr_t)self, 1ull);
                }
                pos = engine_load_i32(self + 0x4cu);
            }
            const uint8_t *buf = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x60u);
            self[0x28u] = buf[(uint32_t)pos];
            engine_store_i32(self + 0x4cu, pos + 1);
            avail = 8u;
            self[0x29u] = 8u;
        }
        const int32_t diff = nbits - (int32_t)avail;
        if (diff >= 0) {
            out |= (uint32_t)self[0x28u] << ((uint32_t)diff & 31u);
            self[0x29u] = 0u;
            nbits = diff;
        } else {
            const uint32_t keep = (uint32_t)((int32_t)avail - nbits);
            const uint32_t cur = (uint32_t)self[0x28u];
            out |= cur >> (keep & 31u);
            self[0x28u] = (uint8_t)(cur & (((1u << (keep & 31u)) + 0xffu)));
            self[0x29u] = (uint8_t)keep;
            break;
        }
    }
    return out;
}

static ABI uint32_t native_sf_read_uint(uint8_t *self, int32_t nbits) {
    return scaleform_read_uint_core(NULL, self, nbits);
}

static void native_sf_read_uint_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = (uint64_t)scaleform_read_uint_core(cpu, (uint8_t *)(uintptr_t)r->r[7], (int32_t)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

/* ---- Dinkumware 2-level hash_map lookup: 0x221eaa0 (+0x1c8) & 0x2236c40 (+0x128) ---- */
static inline uint64_t dinkum_park_miller_hash(uint32_t key) {
    const int64_t x = (int64_t)((uint64_t)key ^ 0xdeadbeefull);
    const int64_t q = x / 127773ll;
    const int64_t r = x % 127773ll;
    const int64_t h = 16807ll * r - 2836ll * q;
    return (uint64_t)(h >= 0 ? h : (h + INT64_MAX));
}

static uint64_t dinkum_bucket_find_ge(const uint8_t *table, size_t base_off, uint32_t key) {
    const uint64_t mask = engine_load_u64(table + base_off + 0x40u);
    const uint64_t max_idx = engine_load_u64(table + base_off + 0x48u);
    uint64_t idx = dinkum_park_miller_hash(key) & mask;
    if (max_idx <= idx) {
        idx += ~(mask >> 1);
    }
    const uint64_t end = engine_load_u64(table + base_off);
    const uint8_t *vec = (const uint8_t *)(uintptr_t)engine_load_u64(table + base_off + 0x20u);
    uint64_t node = engine_load_u64(vec + idx * 48u + 0x10u);
    if (node == end) return end;

    const uint64_t bucket_end_ptr = engine_load_u64(vec + (idx * 2u + 1u) * 24u + 0x10u);
    const uint64_t stop = engine_load_u64((const uint8_t *)(uintptr_t)bucket_end_ptr);
    while (node != stop) {
        const uint32_t nkey = engine_load_u32((const uint8_t *)(uintptr_t)(node + 0x10u));
        if (nkey >= key) {
            return (nkey == key) ? node : end;
        }
        node = engine_load_u64((const uint8_t *)(uintptr_t)node);
    }
    return end;
}

static uint64_t dinkum_hash2_lookup_core(uint8_t *map, const uint64_t *key_ptr, size_t miss_off) {
    const uint64_t raw = engine_load_u64((const uint8_t *)key_ptr);
    uint32_t k0 = (uint32_t)raw;
    uint32_t k1 = (uint32_t)(raw >> 32);
    if (k0 == 0xffffffffu && k1 == 0xffffffffu) {
        k0 = 1u;
        k1 = 0u;
    }

    const uint64_t outer_end = engine_load_u64(map + 0x10u);
    uint64_t outer = dinkum_bucket_find_ge(map, 0x10u, k0);
    if (outer != outer_end) {
        const uint8_t *sub = (const uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(outer + 0x18u));
        const uint64_t inner_end = engine_load_u64(sub + 0x08u);
        const uint64_t inner = dinkum_bucket_find_ge(sub, 0x08u, k1);
        if (inner != inner_end) {
            return engine_load_u64((const uint8_t *)(uintptr_t)(inner + 0x18u));
        }
    }

    /* Fallback lookup with sentinel key (1, 0) */
    outer = dinkum_bucket_find_ge(map, 0x10u, 1u);
    if (outer != outer_end) {
        const uint8_t *sub = (const uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(outer + 0x18u));
        const uint64_t inner_end = engine_load_u64(sub + 0x08u);
        const uint64_t inner = dinkum_bucket_find_ge(sub, 0x08u, 0u);
        if (inner != inner_end) {
            return engine_load_u64((const uint8_t *)(uintptr_t)(inner + 0x18u));
        }
    }

    return (uint64_t)(uintptr_t)(map + miss_off);
}

static ABI uint64_t native_hash2_1c8(uint8_t *map, const uint64_t *key) {
    return dinkum_hash2_lookup_core(map, key, 0x1c8u);
}

static void native_hash2_1c8_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = dinkum_hash2_lookup_core((uint8_t *)(uintptr_t)r->r[7],
                                       (const uint64_t *)(uintptr_t)r->r[6], 0x1c8u);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint64_t native_hash2_128(uint8_t *map, const uint64_t *key) {
    return dinkum_hash2_lookup_core(map, key, 0x128u);
}

static void native_hash2_128_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    r->r[0] = dinkum_hash2_lookup_core((uint8_t *)(uintptr_t)r->r[7],
                                       (const uint64_t *)(uintptr_t)r->r[6], 0x128u);
    r->rip = engine_pop_ret_rc(r);
}

/* ---- GX 1025-entry RGB gamma LUT generator (0x219e740, 255 B) ---- */
static inline float gx_gamma_clamp01(float p) {
    if (0.0f > p) return 0.0f;
    return (1.0f < p) ? 1.0f : p;
}

static void gx_gamma_lut_core(const uint8_t *params, float *out_rgb) {
    const float exp_r = engine_load_f32(params + 0x08u) / engine_load_f32(params + 0x14u);
    const float exp_g = engine_load_f32(params + 0x0cu) / engine_load_f32(params + 0x18u);
    const float exp_b = engine_load_f32(params + 0x10u) / engine_load_f32(params + 0x1cu);
    const float inv_1024 = 1.0f / 1024.0f;
    for (int i = 0; i < 1025; ++i) {
        const float x = (float)i * inv_1024;
        out_rgb[i * 3 + 0] = gx_gamma_clamp01(powf(x, exp_r));
        out_rgb[i * 3 + 1] = gx_gamma_clamp01(powf(x, exp_g));
        out_rgb[i * 3 + 2] = gx_gamma_clamp01(powf(x, exp_b));
    }
}

static ABI void native_gx_gamma_lut(const uint8_t *params, float *out_rgb) {
    gx_gamma_lut_core(params, out_rgb);
}

static void native_gx_gamma_lut_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    gx_gamma_lut_core((const uint8_t *)(uintptr_t)r->r[7], (float *)(uintptr_t)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

/* ---- Scaleform::RefCountBaseGC::release (0x23ee1e0, 335 B) ---- */
static void sf_gc_release_core(BbCpu *cpu, uint8_t *obj) {
    uint32_t rc = engine_load_u32(obj + 0x20u);
    if ((rc & 0x3fffffu) != 0u) {
        if ((rc & 0x70000000u) == 0x30000000u) return;
        if ((rc & 0x81000000u) != 0u) {
            rc = (rc & 0x8fffffffu) | 0x30000000u;
            engine_store_u32(obj + 0x20u, rc);
            return;
        }
        const uint64_t raw_mgr = engine_load_u64(obj + 0x08u);
        uint8_t *mgr = (uint8_t *)(uintptr_t)(raw_mgr & ~3ull);
        if (mgr[0x94u] & 0x08u) return;
        const size_t list_off = 0x10u + (size_t)(raw_mgr & 3ull) * 0x10u;
        uint64_t head = engine_load_u64(mgr + list_off);
        engine_store_u64(obj + 0x10u, head);
        engine_store_u64(obj + 0x18u, 0ull);
        if (head != 0ull) {
            engine_store_u64((uint8_t *)(uintptr_t)(head + 0x18u), (uint64_t)(uintptr_t)obj);
        }
        engine_store_u64(mgr + list_off, (uint64_t)(uintptr_t)obj);
        engine_store_u32(mgr + list_off + 0x08u, engine_load_u32(mgr + list_off + 0x08u) + 1u);
        rc = (rc & 0x0fffffffu) | 0xb0000000u;
        engine_store_u32(obj + 0x20u, rc);
        return;
    }

    if (rc & 0x02000000u) {
        if (cpu != NULL) {
            const uint64_t vtbl = engine_load_u64(obj);
            eng_call_abi1(cpu, (uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x18u)),
                          (uintptr_t)obj);
        }
        rc = engine_load_u32(obj + 0x20u);
    }
    if (rc & 0x01000000u) {
        engine_store_u32(obj + 0x20u, rc | 0x00800000u);
        return;
    }

    const uint32_t cleared = rc & 0x8fffffffu;
    engine_store_u32(obj + 0x20u, cleared);
    if ((int32_t)cleared < 0 && (rc & 0x81000000u) == 0x80000000u) {
        const uint64_t raw_mgr = engine_load_u64(obj + 0x08u);
        uint8_t *mgr = (uint8_t *)(uintptr_t)(raw_mgr & ~3ull);
        const size_t list_off = 0x10u + (size_t)(raw_mgr & 3ull) * 0x10u;
        const uint64_t next = engine_load_u64(obj + 0x10u);
        const uint64_t prev = engine_load_u64(obj + 0x18u);
        if (prev != 0ull) {
            engine_store_u64((uint8_t *)(uintptr_t)(prev + 0x10u), next);
        } else {
            engine_store_u64(mgr + list_off, next);
        }
        if (next != 0ull) {
            engine_store_u64((uint8_t *)(uintptr_t)(next + 0x18u), prev);
        }
        engine_store_u64(obj + 0x18u, 0ull);
        engine_store_u64(obj + 0x10u, 0ull);
        engine_store_u32(obj + 0x20u, rc & 0x0fffffffu);
        engine_store_u32(mgr + list_off + 0x08u, engine_load_u32(mgr + list_off + 0x08u) - 1u);
    }

    if (cpu != NULL) {
        const uint64_t vtbl = engine_load_u64(obj);
        eng_call_abi1(cpu, (uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)(vtbl + 0x20u)),
                      (uintptr_t)obj);
    }
}

static ABI void native_sf_gc_release(uint8_t *obj) {
    sf_gc_release_core(NULL, obj);
}

static void native_sf_gc_release_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    sf_gc_release_core(cpu, (uint8_t *)(uintptr_t)r->r[7]);
    r->rip = engine_pop_ret_rc(r);
}

/* ============================================================================
 * 0x21d0640: CG::MeshRenderer::drawMesh (2621 B)
 * 0x21cfb30: CG::ModelRenderer::drawModel (1640 B)
 * 0x0e573d0: FD4::Material::apply (1567 B)
 * ============================================================================ */

static void draw_mesh_skin_pair_a(BbCpu *cpu, uint8_t *draw_ctx, const uint8_t *inst,
                                  uint8_t *skin_buf) {
    const uint64_t ctx_vt = engine_load_u64(draw_ctx);
    const uint64_t fn40 = engine_load_u64((const uint8_t *)(uintptr_t)(ctx_vt + 0x40u));
    const uint64_t sb_b0 = engine_load_u64(skin_buf + 0xb0u);
    uint64_t a1 = 0u;
    uint64_t a2 = 0u;
    if (((const uint8_t *)(uintptr_t)sb_b0)[0x200u] != 0u) {
        const int64_t cur = (int64_t)engine_load_i32(skin_buf + 0x98u);
        const uint64_t arr1 = engine_load_u64(skin_buf + 0x10u);
        const uint64_t arr2 = engine_load_u64(skin_buf + 0x18u);
        a1 = engine_load_u64((const uint8_t *)(uintptr_t)(arr1 + (uint64_t)(cur * 8)));
        a2 = engine_load_u64((const uint8_t *)(uintptr_t)(arr2 + (uint64_t)(cur * 8)));
    }
    eng_call_abi3(cpu, (uintptr_t)fn40, (uint64_t)(uintptr_t)draw_ctx, a1, a2);

    const uint64_t ctx_vt2 = engine_load_u64(draw_ctx);
    const uint64_t fn48 = engine_load_u64((const uint8_t *)(uintptr_t)(ctx_vt2 + 0x48u));
    skin_buf = (uint8_t *)(uintptr_t)engine_load_u64(inst + 0x08u);
    const int32_t cur2 = engine_load_i32(skin_buf + 0x98u);
    uint32_t prev = (uint32_t)(cur2 - 1);
    if (cur2 <= 0) {
        prev = (uint32_t)(engine_load_u32(skin_buf + 0x9cu) + prev);
    }
    const uint64_t sb_b0_2 = engine_load_u64(skin_buf + 0xb0u);
    uint64_t b1 = 0u;
    uint64_t b2 = 0u;
    if (((const uint8_t *)(uintptr_t)sb_b0_2)[0x200u] != 0u) {
        const int64_t pi = (int64_t)(int32_t)prev;
        const uint64_t arr1 = engine_load_u64(skin_buf + 0x10u);
        const uint64_t arr2 = engine_load_u64(skin_buf + 0x18u);
        b1 = engine_load_u64((const uint8_t *)(uintptr_t)(arr1 + (uint64_t)(pi * 8)));
        b2 = engine_load_u64((const uint8_t *)(uintptr_t)(arr2 + (uint64_t)(pi * 8)));
    }
    eng_call_abi3(cpu, (uintptr_t)fn48, (uint64_t)(uintptr_t)draw_ctx, b1, b2);
}

static void draw_mesh_skin_pair_b(BbCpu *cpu, uint8_t *draw_ctx, const uint8_t *mesh,
                                  const uint8_t *inst, uint8_t *skin_buf) {
    const uint64_t ctx_vt = engine_load_u64(draw_ctx);
    const uint64_t fn30 = engine_load_u64((const uint8_t *)(uintptr_t)(ctx_vt + 0x30u));
    const int64_t cur = (int64_t)engine_load_i32(skin_buf + 0x98u);
    uint64_t a1_addr;
    if (((const uint8_t *)(uintptr_t)engine_load_u64(skin_buf + 0xb0u))[0x200u] != 0u) {
        a1_addr = engine_load_u64(skin_buf + 0x08u) + (uint64_t)(cur * 8);
    } else {
        const uint64_t base0 = engine_load_u64(skin_buf + 0x00u);
        const uint64_t m_idx = (uint64_t)engine_load_u16(mesh + 0x02u);
        const uint64_t slot_ptr = engine_load_u64(
            (const uint8_t *)(uintptr_t)(base0 + 0x08u + (uint64_t)(cur * 40)));
        a1_addr = slot_ptr + m_idx * 8u;
    }
    eng_call_abi2(cpu, (uintptr_t)fn30, (uint64_t)(uintptr_t)draw_ctx,
                  engine_load_u64((const uint8_t *)(uintptr_t)a1_addr));

    const uint64_t ctx_vt2 = engine_load_u64(draw_ctx);
    const uint64_t fn38 = engine_load_u64((const uint8_t *)(uintptr_t)(ctx_vt2 + 0x38u));
    skin_buf = (uint8_t *)(uintptr_t)engine_load_u64(inst + 0x08u);
    const uint64_t m_idx2 = (uint64_t)engine_load_u16(mesh + 0x02u);
    const int32_t cur2 = engine_load_i32(skin_buf + 0x98u);
    uint32_t prev = (uint32_t)(cur2 - 1);
    if (cur2 <= 0) {
        prev = (uint32_t)(engine_load_u32(skin_buf + 0x9cu) + prev);
    }
    const int64_t pi = (int64_t)(int32_t)prev;
    uint64_t b1_addr;
    if (((const uint8_t *)(uintptr_t)engine_load_u64(skin_buf + 0xb0u))[0x200u] != 0u) {
        b1_addr = engine_load_u64(skin_buf + 0x08u) + (uint64_t)(pi * 8);
    } else {
        const uint64_t base0 = engine_load_u64(skin_buf + 0x00u);
        const uint64_t slot_ptr = engine_load_u64(
            (const uint8_t *)(uintptr_t)(base0 + 0x08u + (uint64_t)(pi * 40)));
        b1_addr = slot_ptr + m_idx2 * 8u;
    }
    eng_call_abi2(cpu, (uintptr_t)fn38, (uint64_t)(uintptr_t)draw_ctx,
                  engine_load_u64((const uint8_t *)(uintptr_t)b1_addr));
}

static void draw_mesh_skin_c(BbCpu *cpu, uint8_t *model, uint8_t *draw_ctx,
                             const uint8_t *mesh, const uint8_t *inst) {
    const uint64_t base = g_engine_image_base;
    const uint64_t inst_zero = engine_load_u64(inst + 0x00u);
    eng_call_abi4(cpu, base + ENG_DRAW_MESH_SKIN_C1_OFFSET,
                  (uint64_t)(uintptr_t)model, (uint64_t)(uintptr_t)draw_ctx,
                  (uint64_t)(uintptr_t)mesh, inst_zero);
    const uint64_t ctx_180 = engine_load_u64(draw_ctx + 0x180u);
    if (ctx_180 != 0u) {
        eng_call_abi4(cpu, base + ENG_DRAW_MESH_SKIN_C2_OFFSET,
                      (uint64_t)(uintptr_t)model, (uint64_t)(uintptr_t)draw_ctx,
                      (uint64_t)(uintptr_t)mesh, ctx_180);
    }
}

static void draw_mesh_core(BbCpu *cpu, uint8_t *model, uint8_t *draw_ctx,
                           const uint8_t *mesh, const uint8_t *mat,
                           const uint8_t *inst, uint32_t instance_count) {
    const uint64_t base = g_engine_image_base;
    uint8_t *rs_state = (uint8_t *)(uintptr_t)engine_load_u64(draw_ctx + 0xf8u);
    const uint32_t ctx_170 = engine_load_u32(draw_ctx + 0x170u);
    const uint32_t cull_mode_row = ((ctx_170 & 0x200u) != 0u) ? 2u : ((ctx_170 >> 7) & 1u);
    const uint32_t flag_2 = ctx_170 & 2u;
    const uint32_t flag_4 = ctx_170 & 4u;
    const uint32_t flag_8 = ctx_170 & 8u;
    const uint32_t cur_lod = engine_load_u32(draw_ctx + 0x18u);
    uint8_t *const g0 = (uint8_t *)(uintptr_t)engine_load_u64(draw_ctx + 0x08u);
    uint8_t *const gx_ctx = (uint8_t *)(uintptr_t)engine_load_u64(g0 + 0x00u);

    uint8_t r18 = rs_state[0x18u];
    if ((mat[0x18u] & 8u) != 0u) r18 |= 8u;
    else r18 &= 0xf7u;
    rs_state[0x18u] = r18;
    rs_state[0x30u] |= 1u;

    uint8_t *skin_buf = (uint8_t *)(uintptr_t)engine_load_u64(inst + 0x08u);
    if (skin_buf != NULL && mat[0x2cu] != 0u) {
        draw_mesh_skin_pair_a(cpu, draw_ctx, inst, skin_buf);
    } else if ((draw_ctx[0x171u] & 1u) != 0u && mat[0x1du] != 0u) {
        if (skin_buf == NULL) {
            draw_mesh_skin_c(cpu, model, draw_ctx, mesh, inst);
        } else if (skin_buf[0xa4u] != 0u) {
            draw_mesh_skin_pair_a(cpu, draw_ctx, inst, skin_buf);
        } else {
            draw_mesh_skin_pair_b(cpu, draw_ctx, mesh, inst, skin_buf);
        }
    } else {
        if (skin_buf == NULL) {
            draw_mesh_skin_c(cpu, model, draw_ctx, mesh, inst);
        } else {
            draw_mesh_skin_pair_b(cpu, draw_ctx, mesh, inst, skin_buf);
        }
    }

    uint8_t s18 = rs_state[0x18u];
    if (flag_8 != 0u) s18 |= 1u;
    else s18 &= 0xfeu;
    rs_state[0x18u] = s18;
    rs_state[0x30u] |= 1u;

    const uint8_t *vb_indices = (const uint8_t *)(uintptr_t)engine_load_u64(mesh + 0x38u);
    const uint8_t *vb_array = (const uint8_t *)(uintptr_t)engine_load_u64(model + 0x170u);
    const int64_t idx0 = (int64_t)engine_load_i32(vb_indices);
    const uint32_t base0 = engine_load_u32(vb_array + (uint64_t)(idx0 * 0x90) + 0x6cu);
    const uint16_t vb_count_check = engine_load_u16(mesh + 0x2au);
    uint8_t uniform_vb = 1u;
    uint32_t uniform_stride = base0;
    for (uint32_t vi = 1u; vi < (uint32_t)vb_count_check; ++vi) {
        const int64_t idx = (int64_t)engine_load_i32(vb_indices + (uint64_t)vi * 4u);
        const uint32_t b = engine_load_u32(vb_array + (uint64_t)(idx * 0x90) + 0x6cu);
        if (b != base0) {
            uniform_vb = 0u;
            uniform_stride = 0u;
            break;
        }
    }

    const uint16_t fs_count = engine_load_u16(mesh + 0x28u);
    for (uint32_t fsi = 0u; fsi < (uint32_t)fs_count; ++fsi) {
        const uint8_t *fs_indices = (const uint8_t *)(uintptr_t)engine_load_u64(mesh + 0x30u);
        const int64_t fs_idx = (int64_t)engine_load_i32(fs_indices + (uint64_t)fsi * 4u);
        const uint8_t *fs_array = (const uint8_t *)(uintptr_t)engine_load_u64(model + 0x138u);
        const uint8_t *fs = fs_array + (uint64_t)(fs_idx * 0x20);
        const uint32_t fs_flags = engine_load_u32(fs + 0x00u);
        if ((int32_t)fs_flags < 0 && flag_2 == 0u) continue;
        if ((int32_t)fs_flags >= 0 && flag_4 == 0u) continue;
        const uint32_t fs_lod = (fs_flags >> 24) & 0xfu;
        if (fs_lod != cur_lod) continue;

        const uint32_t fs_cull = engine_load_u32(fs + 0x0cu);
        const uint8_t cull_val = *(const uint8_t *)(uintptr_t)(
            base + ENG_DRAW_MESH_CULL_TBL_OFFSET + (uint64_t)cull_mode_row * 12u +
            (uint64_t)fs_cull * 4u);
        uint8_t c18 = rs_state[0x18u];
        c18 = (uint8_t)((c18 & 0xf9u) | ((uint8_t)(cull_val << 1) & 0x06u));
        rs_state[0x18u] = c18;
        rs_state[0x30u] |= 1u;

        const uint64_t lp = engine_load_u64(mesh + 0x40u);
        const uint64_t lp_vt = engine_load_u64((const uint8_t *)(uintptr_t)lp);
        const uint64_t lp_fn = engine_load_u64((const uint8_t *)(uintptr_t)(lp_vt + 0x10u));
        const uint64_t il = eng_call_abi5(
            cpu, (uintptr_t)lp_fn, lp,
            (uint64_t)engine_load_u32(draw_ctx + 0x100u),
            (uint64_t)engine_load_u32(draw_ctx + 0x20u),
            (uint64_t)engine_load_u32(draw_ctx + 0x104u),
            (uint64_t)engine_load_u32(draw_ctx + 0x108u));
        if (il == 0u) continue;

        engine_store_u64(gx_ctx + 0x260u, il);
        uint8_t *cmd = (uint8_t *)(uintptr_t)engine_load_u64(gx_ctx + 0x08u);
        engine_store_u64(cmd + 0xb730u, il);
        const uint64_t ib_obj = engine_load_u64(fs + 0x18u);
        const uint64_t ib_ptr = engine_load_u64((const uint8_t *)(uintptr_t)(ib_obj + 0x10u));
        const uint32_t ib_fmt = engine_load_u32(fs + 0x08u);
        engine_store_u64(gx_ctx + 0x270u, ib_ptr);
        engine_store_u32(gx_ctx + 0x278u, ib_fmt);
        engine_store_u32(gx_ctx + 0x27cu, 0u);
        engine_store_u64(cmd + 0xb740u, ib_ptr);
        engine_store_u32(cmd + 0xb748u, ib_fmt);
        engine_store_u32(cmd + 0xb74cu, 0u);

        const uint16_t vbc = engine_load_u16(mesh + 0x2au);
        for (uint32_t vi = 0u; vi < (uint32_t)vbc; ++vi) {
            const uint8_t *vbi_p = (const uint8_t *)(uintptr_t)engine_load_u64(mesh + 0x38u);
            const int64_t vbi = (int64_t)engine_load_i32(vbi_p + (uint64_t)vi * 4u);
            const uint8_t *vba_p = (const uint8_t *)(uintptr_t)engine_load_u64(model + 0x170u);
            const uint8_t *vb = vba_p + (uint64_t)(vbi * 0x90);
            const uint32_t vb_str_init = engine_load_u32(vb + 0x68u);
            const uint32_t vb_offset = uniform_vb
                ? engine_load_u32(vb + 0x78u)
                : (uint32_t)((int32_t)engine_load_u32(vb + 0x6cu) * (int32_t)vb_str_init +
                             (int32_t)engine_load_u32(vb + 0x78u));
            const uint64_t vb_hook = engine_load_u64(inst + 0x18u);
            if (vb_hook != 0u) {
                struct {
                    uint32_t slot;
                    uint32_t offset;
                    uint64_t vb;
                    uint64_t mesh;
                    uint64_t inst;
                } hook_arg = {vi, vb_offset, (uint64_t)(uintptr_t)vb,
                              (uint64_t)(uintptr_t)mesh, (uint64_t)(uintptr_t)inst};
                const uint64_t hv = engine_load_u64((const uint8_t *)(uintptr_t)vb_hook);
                const uint64_t hfn = engine_load_u64((const uint8_t *)(uintptr_t)(hv + 0x10u));
                const uint8_t skip = (uint8_t)eng_call_abi3(
                    cpu, (uintptr_t)hfn, vb_hook, (uint64_t)(uintptr_t)draw_ctx,
                    (uint64_t)(uintptr_t)&hook_arg);
                if (skip != 0u) continue;
            }
            const uint64_t vb_ptr = engine_load_u64(vb + 0x70u);
            const uint32_t vb_str = engine_load_u32(vb + 0x68u);
            engine_store_u64(gx_ctx + 0x280u + (uint64_t)vi * 8u, vb_ptr);
            engine_store_u32(gx_ctx + 0x380u + (uint64_t)vi * 4u, vb_str);
            engine_store_u32(gx_ctx + 0x400u + (uint64_t)vi * 4u, vb_offset);
            uint8_t *cmd2 = (uint8_t *)(uintptr_t)engine_load_u64(gx_ctx + 0x08u);
            const uint32_t bit = (uint32_t)(1ull << (vi & 63u));
            engine_store_u32(cmd2 + 0x25f0u, engine_load_u32(cmd2 + 0x25f0u) | bit);
            engine_store_u64(cmd2 + 0xb750u + (uint64_t)vi * 8u, vb_ptr);
            engine_store_u32(cmd2 + 0xb850u + (uint64_t)vi * 4u, vb_str);
            engine_store_u32(cmd2 + 0xb8d0u + (uint64_t)vi * 4u, vb_offset);
        }

        const uint64_t post_hook = engine_load_u64(draw_ctx + 0x1b8u);
        if (post_hook != 0u) {
            const uint8_t *vbi_p = (const uint8_t *)(uintptr_t)engine_load_u64(mesh + 0x38u);
            const int64_t idx0_p = (int64_t)engine_load_i32(vbi_p);
            const uint8_t *vba_p = (const uint8_t *)(uintptr_t)engine_load_u64(model + 0x170u);
            const uint64_t vb0 = (uint64_t)(uintptr_t)(vba_p + (uint64_t)(idx0_p * 0x90));
            struct {
                uint32_t one;
                uint32_t zero;
                uint64_t vb0;
                uint64_t mesh;
                uint64_t inst;
            } ph_arg = {1u, 0u, vb0, (uint64_t)(uintptr_t)mesh, (uint64_t)(uintptr_t)inst};
            const uint64_t pv = engine_load_u64((const uint8_t *)(uintptr_t)post_hook);
            const uint64_t pfn = engine_load_u64((const uint8_t *)(uintptr_t)(pv + 0x10u));
            eng_call_abi3(cpu, (uintptr_t)pfn, post_hook, (uint64_t)(uintptr_t)draw_ctx,
                          (uint64_t)(uintptr_t)&ph_arg);
        }

        const uint32_t topo = (engine_load_u32(draw_ctx + 0x20u) == 0u)
            ? engine_load_u32(fs + 0x04u)
            : 0xcu;
        engine_store_u32(gx_ctx + 0x268u, topo);
        uint8_t *cmd3 = (uint8_t *)(uintptr_t)engine_load_u64(gx_ctx + 0x08u);
        engine_store_u32(cmd3 + 0xb738u, topo);

        uint8_t dirty = rs_state[0x30u];
        if ((dirty & 1u) != 0u) {
            uint8_t *r10 = (uint8_t *)(uintptr_t)engine_load_u64(rs_state + 0x10u);
            const uint8_t *r18_ptr = (const uint8_t *)(uintptr_t)engine_load_u64(r10 + 0x18u);
            if (r18_ptr != NULL) {
                uint8_t s18_2 = rs_state[0x18u];
                if (engine_load_u32(r18_ptr + 0x40u) == 6u) s18_2 |= 0x80u;
                else s18_2 &= 0x7fu;
                rs_state[0x18u] = s18_2;
            }
            const uint32_t rs_key = engine_load_u32(rs_state + 0x18u);
            const uint64_t g_mgr = engine_load_u64(
                (const uint8_t *)(uintptr_t)(base + ENG_MAT_MGR_PTR_OFFSET));
            const uint64_t rs_obj = engine_load_u64(
                (const uint8_t *)(uintptr_t)(g_mgr + 0x6e70u + (uint64_t)rs_key * 8u));
            engine_store_u64(r10 + 0x258u, rs_obj);
            uint8_t *r_cmd = (uint8_t *)(uintptr_t)engine_load_u64(r10 + 0x08u);
            engine_store_u64(r_cmd + 0xb970u, rs_obj);
            dirty &= 0xfeu;
            rs_state[0x30u] = dirty;
        }
        if ((dirty & 2u) != 0u) {
            uint8_t *r10 = (uint8_t *)(uintptr_t)engine_load_u64(rs_state + 0x10u);
            const uint64_t ds_obj = engine_load_u64(rs_state + 0x20u);
            const uint8_t ds_ref = rs_state[0x28u];
            engine_store_u64(r10 + 0x210u, ds_obj);
            r10[0x218u] = ds_ref;
            uint8_t *r_cmd = (uint8_t *)(uintptr_t)engine_load_u64(r10 + 0x08u);
            engine_store_u64(r_cmd + 0xbc08u, ds_obj);
            r_cmd[0xbcb4u] = ds_ref;
            rs_state[0x30u] &= 0xfdu;
        }

        const uint32_t index_count = engine_load_u32(fs + 0x10u);
        const uint64_t ib_obj2 = engine_load_u64(fs + 0x18u);
        const uint32_t start_index =
            engine_load_u32((const uint8_t *)(uintptr_t)(ib_obj2 + 0x08u)) +
            engine_load_u32(fs + 0x14u);
        memset(gx_ctx + 0x1670u, 0, 0xb8u);
        engine_store_u64(gx_ctx + 0x1680u, 0xeull);
        engine_store_u64(gx_ctx + 0x1688u, 0x8ull);
        uint8_t *draw_cmd = (uint8_t *)(uintptr_t)engine_load_u64(gx_ctx + 0x08u);
        const uint64_t state_ptr = (uint64_t)(uintptr_t)(draw_cmd + 0xb730u);
        if (instance_count == 1u) {
            eng_call_abi5(cpu, base + ENG_DRAW_INDEXED_OFFSET,
                          (uint64_t)(uintptr_t)draw_cmd, state_ptr,
                          (uint64_t)index_count, (uint64_t)start_index,
                          (uint64_t)uniform_stride);
        } else {
            eng_call_abi6(cpu, base + ENG_DRAW_INDEXED_INST_OFFSET,
                          (uint64_t)(uintptr_t)draw_cmd, state_ptr,
                          (uint64_t)index_count, (uint64_t)instance_count,
                          (uint64_t)start_index, (uint64_t)uniform_stride);
        }
    }
}

static ABI void native_draw_mesh(void *model_p, void *draw_ctx_p, void *mesh_p,
                                 void *mat_p, void *inst_p, uint32_t instance_count) {
    atomic_fetch_add_explicit(&g_draw_mesh_calls, 1u, memory_order_relaxed);
    draw_mesh_core(NULL, (uint8_t *)model_p, (uint8_t *)draw_ctx_p,
                   (const uint8_t *)mesh_p, (const uint8_t *)mat_p,
                   (const uint8_t *)inst_p, instance_count);
}

static void native_draw_mesh_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_draw_mesh_calls, 1u, memory_order_relaxed);
    draw_mesh_core(cpu,
                   (uint8_t *)(uintptr_t)r->r[7],
                   (uint8_t *)(uintptr_t)r->r[6],
                   (const uint8_t *)(uintptr_t)r->r[2],
                   (const uint8_t *)(uintptr_t)r->r[1],
                   (const uint8_t *)(uintptr_t)r->r[8],
                   (uint32_t)r->r[9]);
    r->rip = engine_pop_ret_rc(r);
}

static void draw_model_close_mat(BbCpu *cpu, uint8_t *draw_ctx, uint64_t cur_mat) {
    if (cur_mat == 0u) return;
    const uint64_t obs1 = engine_load_u64(draw_ctx + 0x1a0u);
    if (obs1 != 0u) {
        uint64_t m_copy = cur_mat;
        const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obs1);
        const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x20u));
        eng_call_abi3(cpu, (uintptr_t)fn, obs1, (uint64_t)(uintptr_t)draw_ctx,
                      (uint64_t)(uintptr_t)&m_copy);
    }
    const uint64_t obs2 = engine_load_u64(draw_ctx + 0x1a8u);
    if (obs2 != 0u) {
        uint64_t m_copy = cur_mat;
        const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obs2);
        const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x20u));
        eng_call_abi3(cpu, (uintptr_t)fn, obs2, (uint64_t)(uintptr_t)draw_ctx,
                      (uint64_t)(uintptr_t)&m_copy);
    }
    const uint64_t m_vt = engine_load_u64((const uint8_t *)(uintptr_t)cur_mat);
    const uint64_t m_fn = engine_load_u64((const uint8_t *)(uintptr_t)(m_vt + 0x20u));
    eng_call_abi2(cpu, (uintptr_t)m_fn, cur_mat, (uint64_t)(uintptr_t)draw_ctx);
}

static void draw_model_core(BbCpu *cpu, uint8_t *model, uint8_t *mat_resolver,
                            uint8_t *draw_ctx, uint32_t instance_count,
                            const uint8_t *instances, uint8_t skip_pre_cb) {
    const uint64_t base = g_engine_image_base;
    const uint32_t raw_170 = engine_load_u32(draw_ctx + 0x170u);
    const uint32_t mesh_req_mask = (raw_170 & 2u) | ((raw_170 >> 2) & 1u);
    const uint32_t orig_lod = engine_load_u32(draw_ctx + 0x18u);
    const uint64_t ctx_mask_lo = engine_load_u64(draw_ctx + 0x30u);
    const uint64_t ctx_mask_hi = engine_load_u64(draw_ctx + 0x38u);
    const uint32_t ctx_layer_mask = engine_load_u32(draw_ctx + 0x40u);

    uint8_t inst_opt = (instance_count < 2u) ? 0u : ((draw_ctx[0x179u] & 1u) == 0u ? 1u : 0u);
    if (inst_opt == 0u && skip_pre_cb == 0u) {
        const uint32_t flag = (engine_load_u32(draw_ctx + 0x178u) >> 8) & 1u;
        engine_store_u32(draw_ctx + 0x108u, flag);
        const uint64_t inst0 = engine_load_u64(instances);
        const uint64_t cb_obj = engine_load_u64((const uint8_t *)(uintptr_t)(inst0 + 0x10u));
        if (cb_obj != 0u) {
            const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)cb_obj);
            const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x10u));
            eng_call_abi3(cpu, (uintptr_t)fn, cb_obj, (uint64_t)(uintptr_t)draw_ctx, 0u);
        }
    }

    if (orig_lod != 0u) {
        const uint32_t lod_bits = engine_load_u32(model + 0xb4u);
        if (((lod_bits >> (orig_lod & 31u)) & 1u) == 0u) {
            uint32_t new_lod = 0u;
            uint32_t cur = orig_lod - 1u;
            while (cur != 0u) {
                const uint32_t next = cur - 1u;
                if (((lod_bits >> (cur & 31u)) & 1u) != 0u) {
                    new_lod = next + 1u;
                    break;
                }
                cur = next;
            }
            engine_store_u32(draw_ctx + 0x18u, new_lod);
        }
    }

    const uint32_t mesh_count = engine_load_u32(model + 0xa0u);
    if ((int32_t)mesh_count <= 0) {
        engine_store_u32(draw_ctx + 0x18u, orig_lod);
        return;
    }

    const uint8_t inst_mode = (uint8_t)(inst_opt & (instance_count > 1u ? 1u : 0u));
    uint32_t saved_flag8 = (engine_load_u32(draw_ctx + 0x178u) >> 8) & 1u;
    uint32_t prev_submesh_id = 0xffffffffu;
    uint64_t cur_mat = 0u;

    for (uint32_t mesh_idx = 0u; mesh_idx < mesh_count; ++mesh_idx) {
        const uint64_t meshes = engine_load_u64(model + 0xa8u);
        const uint8_t *mesh = (const uint8_t *)(uintptr_t)(meshes + (uint64_t)mesh_idx * 0x48u);
        if ((engine_load_u32(mesh + 0x10u) & mesh_req_mask) != mesh_req_mask) continue;

        const uint32_t mesh_lod = (uint32_t)engine_load_u16(mesh + 0x14u);
        const uint32_t cur_lod = engine_load_u32(draw_ctx + 0x18u);
        if (((mesh_lod >> (cur_lod & 31u)) & 1u) == 0u) continue;

        const uint32_t mat_idx = (uint32_t)engine_load_u16(mesh + 0x00u);
        const uint64_t mr_vt = engine_load_u64(mat_resolver);
        const uint64_t mr_fn = engine_load_u64((const uint8_t *)(uintptr_t)(mr_vt + 0x18u));
        const uint64_t mat = eng_call_abi2(cpu, (uintptr_t)mr_fn,
                                           (uint64_t)(uintptr_t)mat_resolver, (uint64_t)mat_idx);
        if (mat == 0u) continue;

        const uint8_t *mat_p = (const uint8_t *)(uintptr_t)mat;
        if ((engine_load_u32(mat_p + 0x18u) & ctx_layer_mask) == 0u) continue;
        const uint64_t m_lo = engine_load_u64(mat_p + 0x08u);
        const uint64_t m_hi = engine_load_u64(mat_p + 0x10u);
        if (((m_lo & ctx_mask_lo) | (m_hi & ctx_mask_hi)) == 0u) continue;

        if (cur_mat != mat || prev_submesh_id != engine_load_u32(mesh + 0x08u)) {
            draw_model_close_mat(cpu, draw_ctx, cur_mat);
            const uint32_t sub_arg = engine_load_u32(mesh + 0x08u);
            const uint64_t m_vt = engine_load_u64((const uint8_t *)(uintptr_t)mat);
            const uint64_t m_fn = engine_load_u64((const uint8_t *)(uintptr_t)(m_vt + 0x10u));
            const uint8_t ok = (uint8_t)eng_call_abi3(cpu, (uintptr_t)m_fn, mat,
                                                      (uint64_t)sub_arg,
                                                      (uint64_t)(uintptr_t)draw_ctx);
            if (ok == 0u) {
                cur_mat = 0u;
                continue;
            }
            const uint64_t obs1 = engine_load_u64(draw_ctx + 0x1a0u);
            if (obs1 != 0u) {
                uint64_t pair[2] = {mat, (uint64_t)(uintptr_t)mesh};
                const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obs1);
                const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x18u));
                eng_call_abi3(cpu, (uintptr_t)fn, obs1, (uint64_t)(uintptr_t)draw_ctx,
                              (uint64_t)(uintptr_t)pair);
            }
            const uint64_t obs2 = engine_load_u64(draw_ctx + 0x1a8u);
            if (obs2 != 0u) {
                uint64_t pair[2] = {mat, (uint64_t)(uintptr_t)mesh};
                const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obs2);
                const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x18u));
                eng_call_abi3(cpu, (uintptr_t)fn, obs2, (uint64_t)(uintptr_t)draw_ctx,
                              (uint64_t)(uintptr_t)pair);
            }
            prev_submesh_id = engine_load_u32(mesh + 0x08u);
            cur_mat = mat;
        }

        uint32_t ctx_108;
        if (saved_flag8 != 0u) {
            ctx_108 = engine_load_u32(draw_ctx + 0x108u);
        } else {
            ctx_108 = engine_load_u32(draw_ctx + 0x108u);
            if (ctx_108 == 1u) {
                const uint64_t inst0 = engine_load_u64(instances);
                const uint64_t cb_obj = engine_load_u64((const uint8_t *)(uintptr_t)(inst0 + 0x10u));
                if (cb_obj != 0u) {
                    const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)cb_obj);
                    const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x10u));
                    eng_call_abi3(cpu, (uintptr_t)fn, cb_obj, (uint64_t)(uintptr_t)draw_ctx, 0u);
                }
                ctx_108 = engine_load_u32(draw_ctx + 0x108u);
            }
        }

        uint8_t per_inst_cb;
        if (ctx_108 == 0u && inst_mode != 0u) {
            saved_flag8 = 0u;
            per_inst_cb = 1u;
        } else if (ctx_108 == 1u) {
            per_inst_cb = (*(const uint8_t *)(uintptr_t)(base + ENG_DRAW_MODEL_BATCH_BYTE_OFFSET) != 0u) ? 1u : 0u;
            saved_flag8 = 1u;
        } else {
            saved_flag8 = ctx_108;
            per_inst_cb = 0u;
        }

        if ((int32_t)instance_count > 0) {
            const uint64_t mask_lo = (mesh_idx <= 63u) ? (1ull << (mesh_idx & 63u)) : 0ull;
            const uint64_t mask_hi = (mesh_idx > 63u) ? (1ull << ((mesh_idx - 64u) & 63u)) : 0ull;
            for (uint32_t i = 0u; i < instance_count; ++i) {
                const uint8_t *inst = (const uint8_t *)(uintptr_t)engine_load_u64(
                    instances + (uint64_t)i * 8u);
                if (saved_flag8 == 0u) {
                    const uint64_t im_lo = engine_load_u64(mat_p + 0x08u) & engine_load_u64(inst + 0x20u);
                    const uint64_t im_hi = engine_load_u64(mat_p + 0x10u) & engine_load_u64(inst + 0x28u);
                    if ((im_lo | im_hi) == 0u) continue;
                    const uint64_t vis_lo = engine_load_u64(inst + 0x30u) & mask_lo;
                    const uint64_t vis_hi = engine_load_u64(inst + 0x38u) & mask_hi;
                    if ((vis_lo | vis_hi) == 0u) continue;
                }
                uint64_t cb_obj = engine_load_u64(inst + 0x10u);
                if (cb_obj != 0u) {
                    if (per_inst_cb != 0u) {
                        const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)cb_obj);
                        const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x10u));
                        eng_call_abi3(cpu, (uintptr_t)fn, cb_obj,
                                      (uint64_t)(uintptr_t)draw_ctx, (uint64_t)i);
                        cb_obj = engine_load_u64(inst + 0x10u);
                    }
                    const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)cb_obj);
                    const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x18u));
                    const uint32_t m_id = (uint32_t)engine_load_u16(mesh + 0x00u);
                    eng_call_abi4(cpu, (uintptr_t)fn, cb_obj,
                                  (uint64_t)(uintptr_t)draw_ctx, (uint64_t)m_id, mat);
                }
                if (instance_count != 1u) {
                    const uint32_t c108 = engine_load_u32(draw_ctx + 0x108u);
                    if (c108 != 0u) {
                        if (c108 != 1u) continue;
                        if (*(const uint8_t *)(uintptr_t)(base + ENG_DRAW_MODEL_BATCH_BYTE_OFFSET) == 0u)
                            continue;
                    }
                }
                if (g_has_draw_mesh) {
                    draw_mesh_core(cpu, model, draw_ctx, mesh, mat_p, inst, 1u);
                } else {
                    eng_call_abi6(cpu, base + ENG_DRAW_MESH_OFFSET,
                                  (uint64_t)(uintptr_t)model, (uint64_t)(uintptr_t)draw_ctx,
                                  (uint64_t)(uintptr_t)mesh, mat,
                                  (uint64_t)(uintptr_t)inst, 1u);
                }
            }
        }

        if (instance_count >= 2u && engine_load_u32(draw_ctx + 0x108u) != 0u &&
            *(const uint8_t *)(uintptr_t)(base + ENG_DRAW_MODEL_BATCH_BYTE_OFFSET) == 0u) {
            const uint8_t *inst0 = (const uint8_t *)(uintptr_t)engine_load_u64(instances);
            if (g_has_draw_mesh) {
                draw_mesh_core(cpu, model, draw_ctx, mesh, mat_p, inst0, instance_count);
            } else {
                eng_call_abi6(cpu, base + ENG_DRAW_MESH_OFFSET,
                              (uint64_t)(uintptr_t)model, (uint64_t)(uintptr_t)draw_ctx,
                              (uint64_t)(uintptr_t)mesh, mat,
                              (uint64_t)(uintptr_t)inst0, (uint64_t)instance_count);
            }
        }
        saved_flag8 = engine_load_u32(draw_ctx + 0x108u);
    }

    engine_store_u32(draw_ctx + 0x18u, orig_lod);
    draw_model_close_mat(cpu, draw_ctx, cur_mat);
}

static ABI void native_draw_model(void *model_p, void *mat_resolver_p, void *draw_ctx_p,
                                  uint32_t instance_count, const void *instances_p,
                                  uint8_t skip_pre_cb) {
    atomic_fetch_add_explicit(&g_draw_model_calls, 1u, memory_order_relaxed);
    draw_model_core(NULL, (uint8_t *)model_p, (uint8_t *)mat_resolver_p,
                    (uint8_t *)draw_ctx_p, instance_count,
                    (const uint8_t *)instances_p, skip_pre_cb);
}

static void native_draw_model_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_draw_model_calls, 1u, memory_order_relaxed);
    draw_model_core(cpu,
                    (uint8_t *)(uintptr_t)r->r[7],
                    (uint8_t *)(uintptr_t)r->r[6],
                    (uint8_t *)(uintptr_t)r->r[2],
                    (uint32_t)r->r[1],
                    (const uint8_t *)(uintptr_t)r->r[8],
                    (uint8_t)r->r[9]);
    r->rip = engine_pop_ret_rc(r);
}

static inline void mat_leaf_e4b0a0(BbCpu *cpu, uint64_t tbl_ptr, uint32_t slot,
                                   uint32_t sub, uint8_t val) {
    if (g_has_mat_leaf_e4b0a0) {
        const uint64_t p = engine_load_u64((const uint8_t *)(uintptr_t)(tbl_ptr + 8u));
        if (p != 0u) {
            const uint32_t idx = (uint32_t)(sub + slot * 4u);
            engine_store_u32((uint8_t *)(uintptr_t)(p + (uint64_t)idx * 4u), (uint32_t)val);
        }
    } else {
        eng_call_abi4(cpu, g_engine_image_base + ENG_MAT_LEAF_E4B0A0_OFFSET,
                      tbl_ptr, (uint64_t)slot, (uint64_t)sub, (uint64_t)val);
    }
}

static inline uint64_t mat_leaf_229cab0(BbCpu *cpu, uint64_t mgr, uint8_t sel, uint8_t mode) {
    if (g_has_mat_leaf_229cab0) {
        if (mode != 0u) {
            return engine_load_u64(
                (const uint8_t *)(uintptr_t)(mgr + (sel != 0u ? 0x65a0u : 0x6598u)));
        }
        const uint64_t g = engine_load_u64(
            (const uint8_t *)(uintptr_t)(g_engine_image_base + ENG_MAT_DS_GLOBAL_OFFSET));
        const uint64_t p = engine_load_u64((const uint8_t *)(uintptr_t)(g + 0x250u));
        return engine_load_u64(
            (const uint8_t *)(uintptr_t)(p + (sel != 0u ? 0x1d8u : 0x1d0u)));
    }
    return eng_call_abi3(cpu, g_engine_image_base + ENG_MAT_LEAF_229CAB0_OFFSET,
                         mgr, (uint64_t)sel, (uint64_t)mode);
}

static uint8_t mat_apply_core(BbCpu *cpu, uint8_t *self, const uint8_t *param_override,
                              uint32_t submesh_id, uint8_t *draw_ctx) {
    const uint64_t base = g_engine_image_base;
    const uint64_t self_vt0 = engine_load_u64(self);
    const uint64_t self_fn38 = engine_load_u64((const uint8_t *)(uintptr_t)(self_vt0 + 0x38u));
    const uint64_t p_obj = eng_call_abi1(cpu, (uintptr_t)self_fn38, (uint64_t)(uintptr_t)self);
    const uint32_t param_8c = p_obj
        ? engine_load_u32((const uint8_t *)(uintptr_t)(p_obj + 0x8cu))
        : 0u;

    const int8_t b2b1 = (int8_t)draw_ctx[0x2b1u];
    uint8_t dil;
    if (b2b1 != 0 && (b2b1 != -1 || draw_ctx[0x2b0u] != 0u)) {
        dil = 0u;
    } else {
        const float f2fc = engine_load_f32(draw_ctx + 0x2fcu);
        dil = (f2fc < 1.0f) ? 1u : 0u;
    }

    const uint8_t has_p8c = (param_8c != 0u) ? 1u : 0u;
    const uint8_t g_byte = (*(const uint8_t *)(uintptr_t)(base + ENG_MAT_GLOBAL_BYTE_OFFSET) == 0u)
        ? 1u : 0u;
    const uint32_t tech_base = engine_load_u32(draw_ctx + 0x1cu);
    const uint32_t ctx_1d8 = engine_load_u32(draw_ctx + 0x1d8u);
    const uint8_t is_246 = (tech_base == 2u || tech_base == 4u || tech_base == 6u) ? 1u : 0u;
    const uint8_t r1b = (uint8_t)((dil != 0u ? 1u : 0u) | has_p8c);
    const uint8_t r2b = (uint8_t)(g_byte | has_p8c);
    uint32_t new_dil = (r2b == 0u) ? (uint32_t)dil : 1u;
    if ((ctx_1d8 & 0x8000u) != 0u) new_dil = 0u;
    const uint8_t cond_inc = (uint8_t)(r1b & is_246);
    if (cond_inc != 0u) new_dil = 0u;
    const uint32_t tech_id = tech_base + (uint32_t)cond_inc;
    engine_store_u32(draw_ctx + 0x100u, tech_id);

    const uint32_t ctx_20 = engine_load_u32(draw_ctx + 0x20u);
    const uint32_t ctx_178 = engine_load_u32(draw_ctx + 0x178u);
    uint32_t r14_val = (ctx_178 & 0x100u) >> 8;
    const uint8_t in_9_16 = (tech_id > 9u && tech_id < 16u && (ctx_1d8 & 0x4000u) != 0u) ? 1u : 0u;
    const uint32_t r12_val = in_9_16 ? 2u : new_dil;
    if (ctx_20 != 0u && (ctx_178 & 0x100u) != 0u && (ctx_178 & 0x200u) == 0u) {
        r14_val = 0u;
    }
    const uint32_t flag64 = ctx_178 & 0x40u;
    const uint32_t not_flag64 = (flag64 == 0u) ? 1u : 0u;

    uint64_t prog[6] = {0, 0, 0, 0, 0, 0};
    {
        const uint64_t sb = engine_load_u64(self + 0x80u);
        const uint64_t sb_vt = engine_load_u64((const uint8_t *)(uintptr_t)sb);
        const uint64_t sb_fn = engine_load_u64((const uint8_t *)(uintptr_t)(sb_vt + 0x18u));
        const uint64_t gpr[6] = {
            (uint64_t)(uintptr_t)prog,
            sb,
            (uint64_t)submesh_id,
            (uint64_t)tech_id,
            (uint64_t)ctx_20,
            (uint64_t)(uintptr_t)self,
        };
        const uint64_t st_args[3] = {
            (uint64_t)r12_val,
            (uint64_t)not_flag64,
            (uint64_t)(r14_val != 0u ? 1u : 0u),
        };
        bbcpu_call_abi_ext(cpu, (uintptr_t)sb_fn, 6, gpr, 3, st_args, NULL);
    }
    if ((prog[0] == 0u || prog[1] == 0u) && r14_val != 0u) {
        uint64_t prog2[6] = {0, 0, 0, 0, 0, 0};
        const uint64_t sb2 = engine_load_u64(self + 0x80u);
        const uint64_t sb2_vt = engine_load_u64((const uint8_t *)(uintptr_t)sb2);
        const uint64_t sb2_fn = engine_load_u64((const uint8_t *)(uintptr_t)(sb2_vt + 0x18u));
        const uint32_t tech_id2 = engine_load_u32(draw_ctx + 0x100u);
        const uint64_t gpr2[6] = {
            (uint64_t)(uintptr_t)prog2,
            sb2,
            (uint64_t)submesh_id,
            (uint64_t)tech_id2,
            (uint64_t)ctx_20,
            (uint64_t)(uintptr_t)self,
        };
        const uint64_t st_args2[3] = {
            (uint64_t)r12_val,
            (uint64_t)not_flag64,
            0ull,
        };
        bbcpu_call_abi_ext(cpu, (uintptr_t)sb2_fn, 6, gpr2, 3, st_args2, NULL);
        memcpy(prog, prog2, sizeof(prog));
        r14_val = 0u;
    }
    if (prog[0] == 0u || prog[1] == 0u) return 0u;

    engine_store_u32(draw_ctx + 0x100u, (uint32_t)prog[5]);
    engine_store_u32(draw_ctx + 0x104u, (uint32_t)(prog[5] >> 32));
    engine_store_u32(draw_ctx + 0x108u, r14_val & 1u);
    {
        const uint64_t g0 = engine_load_u64(draw_ctx + 0x08u);
        const uint64_t gx = engine_load_u64((const uint8_t *)(uintptr_t)g0);
        eng_call_abi2(cpu, base + ENG_MAT_BIND_PROG_OFFSET, (uint64_t)(uintptr_t)prog, gx);
    }

    uint64_t scope_ctx[2] = {0, 0};
    uint8_t *gx_ctx = (uint8_t *)(uintptr_t)engine_load_u64(draw_ctx + 0xf8u);
    if (engine_load_u64(self + 0x88u) != 0u) {
        const uint64_t ctx_1c0 = engine_load_u64(draw_ctx + 0x1c0u);
        const uint64_t name_ptr = (engine_load_u64(self + 0x58u) >= 8u)
            ? engine_load_u64(self + 0x40u)
            : (uint64_t)(uintptr_t)(self + 0x40u);
        if (g_has_mat_leaf_21c5860) {
            scope_ctx[0] = ctx_1c0
                ? engine_load_u64((const uint8_t *)(uintptr_t)(ctx_1c0 + 8u))
                : 0ull;
            scope_ctx[1] = name_ptr;
        } else {
            eng_call_abi3(cpu, base + ENG_MAT_LEAF_21C5860_OFFSET,
                          (uint64_t)(uintptr_t)scope_ctx, ctx_1c0, name_ptr);
        }
        engine_store_u64(draw_ctx + 0x1e0u, (uint64_t)(uintptr_t)scope_ctx);

        const uint64_t cb_entry = engine_load_u64(self + 0x88u);
        const uint64_t dc_vt = engine_load_u64(draw_ctx);
        const uint64_t dc_fn50 = engine_load_u64((const uint8_t *)(uintptr_t)(dc_vt + 0x50u));
        const uint64_t mat_param_a = eng_call_abi1(cpu, (uintptr_t)dc_fn50,
                                                   (uint64_t)(uintptr_t)draw_ctx);
        eng_call_abi3(cpu, base + ENG_MAT_PARAM_BEGIN_OFFSET,
                      cb_entry, (uint64_t)(uintptr_t)gx_ctx, mat_param_a);

        const uint64_t g0 = engine_load_u64(draw_ctx + 0x08u);
        uint64_t tbl_ptr = 0u;
        if (engine_load_u64(self + 0x98u) != 0u) {
            const uint64_t gx = engine_load_u64((const uint8_t *)(uintptr_t)g0);
            const uint32_t idx = engine_load_u32((const uint8_t *)(uintptr_t)(gx + 0x20a0u));
            tbl_ptr = (uint64_t)idx * 0x28u + engine_load_u64(self + 0xa0u);
        }
        if (tbl_ptr == 0u) {
            const uint64_t mgr = engine_load_u64(
                (const uint8_t *)(uintptr_t)(base + ENG_MAT_MGR_PTR_OFFSET));
            const uint64_t g6070 = engine_load_u64((const uint8_t *)(uintptr_t)(mgr + 0x6070u));
            uint64_t cb_slot = engine_load_u64((const uint8_t *)(uintptr_t)(g6070 + 0x258u));
            uint8_t *gx = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)g0);
            engine_store_u64(gx + 0x978u, cb_slot);
            uint32_t lo = engine_load_u32(gx + 0x9d8u);
            if (lo >= 2u) lo = 2u;
            engine_store_u32(gx + 0x9d8u, lo);
            uint32_t hi = engine_load_u32(gx + 0x9dcu);
            if (hi <= 3u) hi = 3u;
            engine_store_u32(gx + 0x9dcu, hi);
            uint8_t *ctx = (uint8_t *)(uintptr_t)engine_load_u64(gx + 0x08u);
            if (g_has_set_pixel_cb) {
                set_const_bufs_core(ctx, 2u, 1u, &cb_slot, 0x1978u, 0x100000ull);
            } else {
                eng_call_abi5(cpu, base + ENG_SET_PIXEL_CB_OFFSET,
                              (uint64_t)(uintptr_t)ctx,
                              (uint64_t)(uintptr_t)(ctx + 0xb730u),
                              2u, 1u, (uint64_t)(uintptr_t)&cb_slot);
            }
            engine_store_u64(ctx + 0xd538u, cb_slot);
        } else {
            const uint64_t ctx_188 = engine_load_u64(draw_ctx + 0x188u);
            if (ctx_188 != 0u) {
                const uint64_t dc_vt2 = engine_load_u64(draw_ctx);
                const uint64_t dc_fn50_2 = engine_load_u64(
                    (const uint8_t *)(uintptr_t)(dc_vt2 + 0x50u));
                const uint64_t a0 = eng_call_abi1(cpu, (uintptr_t)dc_fn50_2,
                                                  (uint64_t)(uintptr_t)draw_ctx);
                const uint64_t np = (engine_load_u64(self + 0x58u) >= 8u)
                    ? engine_load_u64(self + 0x40u)
                    : (uint64_t)(uintptr_t)(self + 0x40u);
                const uint64_t a5 = engine_load_u64(self + 0x88u);
                eng_call_abi6(cpu, base + ENG_MAT_PARAM_BY_NAME_OFFSET,
                              ctx_188, tbl_ptr, (uint64_t)(uintptr_t)param_override,
                              a0, np, a5);
            }
            const uint64_t np = (engine_load_u64(self + 0x58u) >= 8u)
                ? engine_load_u64(self + 0x40u)
                : (uint64_t)(uintptr_t)(self + 0x40u);
            const uint64_t a2 = engine_load_u64(draw_ctx + 0x1c0u);
            eng_call_abi4(cpu, base + ENG_MAT_PARAM_INST_OFFSET,
                          (uint64_t)(uintptr_t)(self + 0xe0u), tbl_ptr, a2, np);
            if (self[0x1du] != 0u) {
                const uint32_t c170 = engine_load_u32(draw_ctx + 0x170u);
                uint8_t flag = 0u;
                if (((c170 >> 8) & 1u) != 0u) {
                    flag = (((c170 >> 8) & 4u) == 0u) ? 1u : 0u;
                }
                mat_leaf_e4b0a0(cpu, tbl_ptr, 8u, 0u, flag);
            }
            const uint64_t svt = engine_load_u64(self);
            const uint64_t sfn38 = engine_load_u64((const uint8_t *)(uintptr_t)(svt + 0x38u));
            const uint64_t p_obj2 = eng_call_abi1(cpu, (uintptr_t)sfn38,
                                                  (uint64_t)(uintptr_t)self);
            if (p_obj2 != 0u) {
                const uint8_t hx = g_has_mat_has_x
                    ? mat_has_x_core(cpu, (const uint8_t *)(uintptr_t)p_obj2)
                    : (uint8_t)eng_call_abi1(cpu, base + ENG_MAT_HAS_X_OFFSET, p_obj2);
                mat_leaf_e4b0a0(cpu, tbl_ptr, 0u, 0u, (uint8_t)(hx ^ 1u));
            }
            const uint64_t g0_cur = engine_load_u64(draw_ctx + 0x08u);
            const uint64_t gx_cur = engine_load_u64((const uint8_t *)(uintptr_t)g0_cur);
            eng_call_abi5(cpu, base + ENG_MAT_TEX_BIND_OFFSET,
                          tbl_ptr, gx_cur, 2u, 2u, 2u);
        }
        const uint64_t g0_end = engine_load_u64(draw_ctx + 0x08u);
        const uint64_t gx_end = engine_load_u64((const uint8_t *)(uintptr_t)g0_end);
        eng_call_abi3(cpu, base + ENG_MAT_TAIL_OFFSET,
                      (uint64_t)(uintptr_t)(self + 0xe0u), gx_end,
                      (uint64_t)(uintptr_t)draw_ctx);
    }

    const uint64_t mgr = engine_load_u64(
        (const uint8_t *)(uintptr_t)(base + ENG_MAT_MGR_PTR_OFFSET));
    if ((self[0x18u] & 0x8du) != 0u && (engine_load_u32(draw_ctx + 0x1d8u) & 0x20400u) == 0u) {
        const uint64_t ds = mat_leaf_229cab0(cpu, mgr, self[0x1cu], 1u);
        engine_store_u64(gx_ctx + 0x20u, ds);
        const uint8_t f30 = (uint8_t)(gx_ctx[0x30u] | 2u);
        uint8_t f28 = 0u;
        if ((draw_ctx[0x178u] & 4u) != 0u) {
            const uint64_t cb_e = engine_load_u64(self + 0x88u);
            f28 = (((const uint8_t *)(uintptr_t)cb_e)[0x90u] == 0u) ? 1u : 0u;
        }
        if (engine_load_u32(draw_ctx + 0x1cu) == 15u) f28 |= 8u;
        if (self[0x29u] != 0u) f28 |= 4u;
        else if (self[0x25u] != 0u) f28 |= 2u;
        gx_ctx[0x28u] = f28;
        gx_ctx[0x30u] = f30;
    } else {
        uint8_t sel = 1u;
        if (draw_ctx[0x174u] != 0u) {
            const uint64_t cb_e = engine_load_u64(self + 0x88u);
            sel = (((const uint8_t *)(uintptr_t)cb_e)[0x91u] != 0u) ? 1u : 0u;
        }
        const uint64_t ds = mat_leaf_229cab0(cpu, mgr, sel, 0u);
        engine_store_u64(gx_ctx + 0x20u, ds);
        gx_ctx[0x30u] |= 2u;
    }

    uint32_t cat = 1u;
    uint64_t cb_e = engine_load_u64(self + 0x88u);
    if (cb_e != 0u) {
        if (self[0xe0u] != 0u) {
            cat = 8u;
        } else {
            const uint8_t hx = g_has_mat_has_x
                ? mat_has_x_core(cpu, (const uint8_t *)(uintptr_t)cb_e)
                : (uint8_t)eng_call_abi1(cpu, base + ENG_MAT_HAS_X_OFFSET, cb_e);
            if (hx != 0u) {
                cat = 2u;
            } else {
                cb_e = engine_load_u64(self + 0x88u);
                const uint8_t f148 = g_has_mat_leaf_21c4250
                    ? ((const uint8_t *)(uintptr_t)cb_e)[0x148u]
                    : (uint8_t)eng_call_abi1(cpu, base + ENG_MAT_LEAF_21C4250_OFFSET, cb_e);
                if (f148 != 0u) {
                    cat = 0x40u;
                } else {
                    cb_e = engine_load_u64(self + 0x88u);
                    if (((const uint8_t *)(uintptr_t)cb_e)[0xa7u] != 0u) {
                        cat = 0x80u;
                    } else if (engine_load_u32((const uint8_t *)(uintptr_t)(cb_e + 0x8cu)) != 0u) {
                        cat = 4u;
                    } else {
                        cat = 1u;
                    }
                }
            }
        }
    }
    if (engine_load_u32(self + 0x18u) != cat) {
        engine_store_u32(self + 0x18u, cat);
        if (g_has_mat_leaf_edf990) {
            const uint64_t listener = engine_load_u64(self + 0x78u);
            if (listener != 0u) {
                const uint64_t l_vt = engine_load_u64((const uint8_t *)(uintptr_t)listener);
                const uint64_t l_fn = engine_load_u64((const uint8_t *)(uintptr_t)(l_vt + 0x10u));
                eng_call_abi1(cpu, (uintptr_t)l_fn, listener);
            }
        } else {
            eng_call_abi1(cpu, base + ENG_MAT_LEAF_EDF990_OFFSET, (uint64_t)(uintptr_t)self);
        }
    }
    return 1u;
}

static ABI uint8_t native_mat_apply(void *self_p, void *param_override_p,
                                    uint32_t submesh_id, void *draw_ctx_p) {
    atomic_fetch_add_explicit(&g_mat_apply_calls, 1u, memory_order_relaxed);
    return mat_apply_core(NULL, (uint8_t *)self_p, (const uint8_t *)param_override_p,
                          submesh_id, (uint8_t *)draw_ctx_p);
}

static void native_mat_apply_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_apply_calls, 1u, memory_order_relaxed);
    r->r[0] = (uint64_t)mat_apply_core(cpu,
                                       (uint8_t *)(uintptr_t)r->r[7],
                                       (const uint8_t *)(uintptr_t)r->r[6],
                                       (uint32_t)r->r[2],
                                       (uint8_t *)(uintptr_t)r->r[1]);
    r->rip = engine_pop_ret_rc(r);
}

static int draw_mesh_allowed(void) {
    const char *rb = getenv("BB_RENDER_BOUNDARY");
    if (rb && (strcmp(rb, "mesh") == 0 || strcmp(rb, "observe") == 0)) return 0;
    const char *dc = getenv("BB_DRAW_CENSUS");
    if (dc && dc[0] != '\0' && strcmp(dc, "0") != 0) return 0;
    return 1;
}

/* Dispatch vtable[0x18](obj) with optional shortcut through verified wrapper getter 0x1d84520. */
static inline uint64_t eng_vcall1_18_fast(BbCpu *cpu, uint64_t obj) {
    const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obj);
    const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x18u));
    if (g_has_wrap_getter_a && fn == g_engine_image_base + ENG_WRAP_GETTER_A_OFFSET) {
        const uint64_t inner = engine_load_u64((const uint8_t *)(uintptr_t)(obj + 0x10u));
        if (inner == 0u) return 0u;
        const uint64_t ivt = engine_load_u64((const uint8_t *)(uintptr_t)inner);
        const uint64_t ifn = engine_load_u64((const uint8_t *)(uintptr_t)(ivt + 0x18u));
        return eng_call_abi1(cpu, (uintptr_t)ifn, inner);
    }
    return eng_call_abi1(cpu, (uintptr_t)fn, obj);
}

/* Dispatch vtable[0x18](obj, slot) with optional shortcut through verified wrapper getter 0x21cd8e0. */
static inline uint64_t eng_vcall2_18_fast(BbCpu *cpu, uint64_t obj, uint32_t slot) {
    const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)obj);
    const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x18u));
    if (g_has_wrap_getter_b && fn == g_engine_image_base + ENG_WRAP_GETTER_B_OFFSET) {
        const uint64_t arr = engine_load_u64((const uint8_t *)(uintptr_t)(obj + 0x18u));
        if (arr == 0u) return 0u;
        const uint64_t inner = engine_load_u64((const uint8_t *)(uintptr_t)(arr + (uint64_t)slot * 8u));
        if (inner == 0u) return 0u;
        const uint64_t ivt = engine_load_u64((const uint8_t *)(uintptr_t)inner);
        const uint64_t ifn = engine_load_u64((const uint8_t *)(uintptr_t)(ivt + 0x18u));
        return eng_call_abi1(cpu, (uintptr_t)ifn, inner);
    }
    return eng_call_abi2(cpu, (uintptr_t)fn, obj, (uint64_t)slot);
}

/* Shared exact equivalent of 0x0e557f0 (override variant) and 0x0e553b0 (plain variant). */
static uint8_t material_textures_bind_core(BbCpu *cpu, uint8_t *self, uint8_t *param,
                                           uint8_t *override_obj, int has_override) {
    const uint64_t base = g_engine_image_base;
    const uint64_t ctx_holder = engine_load_u64(param + 0x08u);
    uint8_t *ctx_wrap = (uint8_t *)(uintptr_t)engine_load_u64((const uint8_t *)(uintptr_t)ctx_holder);

    const uint64_t begin = engine_load_u64(self + 0x08u);
    const uint64_t end = engine_load_u64(self + 0x10u);
    const int64_t diff_q = (int64_t)(end - begin) >> 3;
    const int32_t count = (int32_t)((uint64_t)diff_q * 0x6db6db6db6db6db7ull);

    _Alignas(16) float uv_table[25][4];
    memset(uv_table, 0, sizeof(uv_table));
    int has_domain = 0;

    if (count > 0) {
        size_t off = 0u;
        for (int32_t i = 0; i < count; ++i, off += 0x38u) {
            const uint8_t *arr = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x08u);
            const uint8_t *ent = arr + off;
            const uint32_t slot = engine_load_u32(ent + 0x00u);

            uint64_t tex_obj = 0u;
            if (has_override) {
                const uint32_t ov_idx = engine_load_u32(ent + 0x28u);
                tex_obj = eng_vcall2_18_fast(cpu, (uint64_t)(uintptr_t)override_obj, ov_idx);
                if (tex_obj == 0u) {
                    const uint8_t *arr2 = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x08u);
                    const uint64_t tex_ref = engine_load_u64(arr2 + off + 0x08u);
                    tex_obj = eng_vcall1_18_fast(cpu, tex_ref);
                }
            } else {
                const uint64_t tex_ref = engine_load_u64(ent + 0x08u);
                tex_obj = eng_vcall1_18_fast(cpu, tex_ref);
            }

            const uint8_t *arr_k = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x08u);
            const uint8_t *ent_k = arr_k + off;
            const uint32_t kind = engine_load_u32(ent_k + 0x10u);
            if (kind == 8u && param[0xf4u] != 0u) {
                continue;
            }

            const uint64_t tex_handle = eng_vcall1_18_fast(cpu, tex_obj);
            engine_store_u64(ctx_wrap + 0x788u + (uint64_t)slot * 8u, tex_handle);

            const uint32_t ps_min = engine_load_u32(ctx_wrap + 0x960u);
            engine_store_u32(ctx_wrap + 0x960u, ps_min >= slot ? slot : ps_min);
            const uint32_t next_slot = slot + 1u;
            const uint32_t ps_max = engine_load_u32(ctx_wrap + 0x964u);
            engine_store_u32(ctx_wrap + 0x964u, ps_max <= next_slot ? next_slot : ps_max);

            uint8_t *gfx = (uint8_t *)(uintptr_t)engine_load_u64(ctx_wrap + 0x08u);
            if (g_has_set_pixel_tex) {
                set_stage_textures_core(gfx, slot, 1u, 0x1968u, 0x1970u);
            } else {
                uint64_t tmp_handle = tex_handle;
                eng_call_abi5(cpu, base + ENG_SET_PIXEL_TEX_OFFSET,
                              (uint64_t)(uintptr_t)gfx,
                              (uint64_t)(uintptr_t)(gfx + 0xb730u),
                              (uint64_t)slot, 1u, (uint64_t)(uintptr_t)&tmp_handle);
            }
            engine_store_u64(gfx + 0xd128u + (uint64_t)slot * 8u, tex_handle);

            if (kind == 0xbu || (param[0xf5u] != 0u && kind == 5u) || (ent_k[0x34u] & 4u) != 0u) {
                engine_store_u64(ctx_wrap + 0xd58u + (uint64_t)slot * 8u, tex_handle);
                const uint32_t ds_min = engine_load_u32(ctx_wrap + 0xf30u);
                engine_store_u32(ctx_wrap + 0xf30u, ds_min >= slot ? slot : ds_min);
                const uint32_t ds_max = engine_load_u32(ctx_wrap + 0xf34u);
                engine_store_u32(ctx_wrap + 0xf34u, ds_max > next_slot ? ds_max : next_slot);

                uint8_t *dgfx = (uint8_t *)(uintptr_t)engine_load_u64(ctx_wrap + 0x08u);
                if (g_has_set_domain_tex) {
                    set_stage_textures_core(dgfx, slot, 1u, 0x0ce8u, 0x0cf0u);
                } else {
                    uint64_t tmp_handle = tex_handle;
                    eng_call_abi5(cpu, base + ENG_SET_DOMAIN_TEX_OFFSET,
                                  (uint64_t)(uintptr_t)dgfx,
                                  (uint64_t)(uintptr_t)(dgfx + 0xb730u),
                                  (uint64_t)slot, 1u, (uint64_t)(uintptr_t)&tmp_handle);
                }
                engine_store_u64(dgfx + 0xc738u + (uint64_t)slot * 8u, tex_handle);
                has_domain = 1;
            }

            const uint8_t *arr_u = (const uint8_t *)(uintptr_t)engine_load_u64(self + 0x08u);
            const uint8_t *ent_u = arr_u + off;
            const int32_t cb_slot_chk = (int32_t)engine_load_u32(param + 0x28u);
            if ((cb_slot_chk >= 0 && slot < 25u) || ent_u[0x2cu] != 0u) {
                const float u_scale = engine_load_f32(ent_u + 0x14u);
                const float v_scale = engine_load_f32(ent_u + 0x18u);
                float t_v = (1.0f - v_scale) * 0.5f;
                float t_u = (1.0f - u_scale) * 0.5f;
                const uint32_t uv_mask = engine_load_u32(param + 0x4cu);
                if (slot < 20u && ((uv_mask >> slot) & 1u)) {
                    t_v = t_v + engine_load_f32(param + 0x54u + (uint64_t)slot * 8u);
                    t_u = t_u + engine_load_f32(param + 0x50u + (uint64_t)slot * 8u);
                }
                int32_t dst_slot = (int32_t)engine_load_u32(ent_u + 0x30u);
                if (dst_slot == -1) dst_slot = (int32_t)slot;
                if (dst_slot >= 0 && dst_slot <= 24) {
                    uv_table[dst_slot][0] = u_scale;
                    uv_table[dst_slot][1] = v_scale;
                    uv_table[dst_slot][2] = t_u;
                    uv_table[dst_slot][3] = t_v;
                }
            }
        }
    }

    const int32_t cb_slot_post = (int32_t)engine_load_u32(param + 0x28u);
    if (cb_slot_post >= 0) {
        const uint64_t cb_handle = eng_vcall2_18_fast(cpu, (uint64_t)(uintptr_t)param,
                                                      (uint32_t)cb_slot_post);
        uint8_t *gfx = (uint8_t *)(uintptr_t)engine_load_u64(ctx_wrap + 0x08u);
        if (g_has_update_cb) {
            update_const_buf_core(cpu, gfx, gfx + 0xb730u, (uint8_t *)(uintptr_t)cb_handle,
                                  0u, 0ull, uv_table, 0u, 0u, 0u);
        } else {
            const uint64_t gpr[6] = {
                (uint64_t)(uintptr_t)gfx,
                (uint64_t)(uintptr_t)(gfx + 0xb730u),
                cb_handle,
                0u,
                0u,
                (uint64_t)(uintptr_t)uv_table,
            };
            const uint64_t stack_args[2] = {0u, 0u};
            bbcpu_call_abi_ext(cpu, base + ENG_UPDATE_CB_OFFSET, 6, gpr, 2, stack_args, NULL);
        }

        const uint32_t ps_slot = engine_load_u32(param + 0x28u);
        engine_store_u64(ctx_wrap + 0x968u + (uint64_t)ps_slot * 8u, cb_handle);
        const uint32_t pcb_min = engine_load_u32(ctx_wrap + 0x9d8u);
        engine_store_u32(ctx_wrap + 0x9d8u, pcb_min >= ps_slot ? ps_slot : pcb_min);
        const uint32_t pcb_next = ps_slot + 1u;
        const uint32_t pcb_max = engine_load_u32(ctx_wrap + 0x9dcu);
        engine_store_u32(ctx_wrap + 0x9dcu, pcb_max > pcb_next ? pcb_max : pcb_next);

        uint8_t *pgfx = (uint8_t *)(uintptr_t)engine_load_u64(ctx_wrap + 0x08u);
        uint64_t cb_arr = cb_handle;
        if (g_has_set_pixel_cb) {
            set_const_bufs_core(pgfx, ps_slot, 1u, &cb_arr, 0x1978u, 0x100000ull);
        } else {
            eng_call_abi5(cpu, base + ENG_SET_PIXEL_CB_OFFSET,
                          (uint64_t)(uintptr_t)pgfx,
                          (uint64_t)(uintptr_t)(pgfx + 0xb730u),
                          (uint64_t)ps_slot, 1u, (uint64_t)(uintptr_t)&cb_arr);
        }
        engine_store_u64(pgfx + 0xd528u + (uint64_t)ps_slot * 8u, cb_arr);

        if (has_domain) {
            const uint32_t ds_slot = engine_load_u32(param + 0x28u);
            engine_store_u64(ctx_wrap + 0xf38u + (uint64_t)ds_slot * 8u, cb_arr);
            const uint32_t dcb_min = engine_load_u32(ctx_wrap + 0xfa8u);
            engine_store_u32(ctx_wrap + 0xfa8u, dcb_min >= ds_slot ? ds_slot : dcb_min);
            const uint32_t dcb_next = ds_slot + 1u;
            const uint32_t dcb_max = engine_load_u32(ctx_wrap + 0xfacu);
            engine_store_u32(ctx_wrap + 0xfacu, dcb_max > dcb_next ? dcb_max : dcb_next);

            uint8_t *dgfx = (uint8_t *)(uintptr_t)engine_load_u64(ctx_wrap + 0x08u);
            if (g_has_set_domain_cb) {
                set_const_bufs_core(dgfx, ds_slot, 1u, &cb_arr, 0x0cf8u, 0x40000ull);
            } else {
                eng_call_abi5(cpu, base + ENG_SET_DOMAIN_CB_OFFSET,
                              (uint64_t)(uintptr_t)dgfx,
                              (uint64_t)(uintptr_t)(dgfx + 0xb730u),
                              (uint64_t)ds_slot, 1u, (uint64_t)(uintptr_t)&cb_arr);
            }
            engine_store_u64(dgfx + 0xcb38u + (uint64_t)ds_slot * 8u, cb_arr);
        }
    }
    return 1u;
}

static ABI uint8_t native_mat_tex_override(void *self, void *param, void *override_obj) {
    atomic_fetch_add_explicit(&g_mat_tex_override_calls, 1u, memory_order_relaxed);
    return material_textures_bind_core(NULL, (uint8_t *)self, (uint8_t *)param,
                                       (uint8_t *)override_obj, 1);
}

static void native_mat_tex_override_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_tex_override_calls, 1u, memory_order_relaxed);
    r->r[0] = (uint64_t)material_textures_bind_core(cpu,
                                                    (uint8_t *)(uintptr_t)r->r[7],
                                                    (uint8_t *)(uintptr_t)r->r[6],
                                                    (uint8_t *)(uintptr_t)r->r[2],
                                                    1);
    r->rip = engine_pop_ret_rc(r);
}

static ABI uint8_t native_mat_tex_bind(void *self, void *param) {
    atomic_fetch_add_explicit(&g_mat_tex_bind_calls, 1u, memory_order_relaxed);
    return material_textures_bind_core(NULL, (uint8_t *)self, (uint8_t *)param, NULL, 0);
}

static void native_mat_tex_bind_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_mat_tex_bind_calls, 1u, memory_order_relaxed);
    r->r[0] = (uint64_t)material_textures_bind_core(cpu,
                                                    (uint8_t *)(uintptr_t)r->r[7],
                                                    (uint8_t *)(uintptr_t)r->r[6],
                                                    NULL,
                                                    0);
    r->rip = engine_pop_ret_rc(r);
}

/* Exact equivalent of 0x227e230 (FD4::SceneNode::collect). */
static void scene_node_collect_core(BbCpu *cpu, uint8_t *node, uint8_t *collector) {
    if (node[0xf4u] == 0u && engine_load_u64(node + 0x30u) == engine_load_u64(node + 0x28u)) {
        return;
    }
    const uint64_t mask = engine_load_u64(collector + 0x08u);
    const uint32_t lo = (uint32_t)mask;
    const uint32_t hi = (uint32_t)(mask >> 32);
    if ((lo & engine_load_u32(node + 0xe8u)) == 0u ||
        (hi & engine_load_u32(node + 0xecu)) == 0u) {
        return;
    }

    const uint64_t cvt0 = engine_load_u64(collector);
    const uint64_t cfn30 = engine_load_u64((const uint8_t *)(uintptr_t)(cvt0 + 0x30u));
    if ((uint8_t)eng_call_abi1(cpu, (uintptr_t)cfn30, (uint64_t)(uintptr_t)collector) != 0u) {
        const uint64_t occ = engine_load_u64(node + 0x18u);
        if (occ != 0u) {
            const int32_t occ_frame = (int32_t)engine_load_u32((const uint8_t *)(uintptr_t)(occ + 0x4cu));
            const uint64_t occ_mgr = engine_load_u64((const uint8_t *)(uintptr_t)(occ + 0x18u));
            const int32_t cur_frame = (int32_t)engine_load_u32((const uint8_t *)(uintptr_t)(occ_mgr + 0x178u));
            if (occ_frame <= cur_frame &&
                (int32_t)engine_load_u32((const uint8_t *)(uintptr_t)(occ + 0x88u)) < 3) {
                return;
            }
        }
    }

    const uint64_t cvt1 = engine_load_u64(collector);
    const uint64_t cfn20_a = engine_load_u64((const uint8_t *)(uintptr_t)(cvt1 + 0x20u));
    if ((uint8_t)eng_call_abi2(cpu, (uintptr_t)cfn20_a, (uint64_t)(uintptr_t)collector,
                               (uint64_t)(uintptr_t)(node + 0xb0u)) == 0u) {
        return;
    }

    const uint64_t base = g_engine_image_base;
    const uint64_t ch_begin = engine_load_u64(node + 0x50u);
    const uint64_t ch_end = engine_load_u64(node + 0x58u);
    const int32_t n_children = (int32_t)((ch_end - ch_begin) >> 3);
    if (n_children > 0) {
        const uint8_t g1 = *(const uint8_t *)(uintptr_t)(base + ENG_SCENE_NODE_G1_OFFSET);
        const uint8_t g2 = *(const uint8_t *)(uintptr_t)(base + ENG_SCENE_NODE_G2_OFFSET);
        const uint8_t g3 = *(const uint8_t *)(uintptr_t)(base + ENG_SCENE_NODE_G3_OFFSET);
        const int allow_par = (g1 == 0u || g2 == 0u) && (g3 != 0u) &&
                              (engine_load_u32(node + 0xf0u) == 0u);
        int did_par = 0;
        if (allow_par) {
            const uint64_t cvt_p = engine_load_u64(collector);
            const uint64_t cfn40 = engine_load_u64((const uint8_t *)(uintptr_t)(cvt_p + 0x40u));
            if ((uint8_t)eng_call_abi1(cpu, (uintptr_t)cfn40,
                                       (uint64_t)(uintptr_t)collector) != 0u) {
                if (cpu != NULL) {
                    BbGuestRegs *r = bbcpu_rc_regs(cpu);
                    const uint64_t saved_rsp = r->r[4];
                    uint64_t sp = saved_rsp - 48u;
                    r->r[4] = sp;
                    uint8_t *job = (uint8_t *)(uintptr_t)sp;
                    uint8_t *rng = (uint8_t *)(uintptr_t)(sp + 24u);
                    engine_store_u64(job + 0x00u, base + ENG_SCENE_NODE_JOB_VT_OFFSET);
                    engine_store_u64(job + 0x08u, (uint64_t)(uintptr_t)node);
                    engine_store_u64(job + 0x10u, (uint64_t)(uintptr_t)collector);
                    engine_store_u32(rng + 0x00u, 0u);
                    engine_store_u32(rng + 0x04u, (uint32_t)n_children);
                    engine_store_u32(rng + 0x08u, 1u);
                    eng_call_abi4(cpu, base + ENG_SCENE_NODE_PAR_DISPATCH_OFFSET,
                                  (uint64_t)(uintptr_t)job, (uint64_t)(uintptr_t)rng, 0u, 1u);
                    r->r[4] = saved_rsp;
                } else {
                    uint64_t job[3] = {
                        base + ENG_SCENE_NODE_JOB_VT_OFFSET,
                        (uint64_t)(uintptr_t)node,
                        (uint64_t)(uintptr_t)collector,
                    };
                    uint32_t rng[3] = {0u, (uint32_t)n_children, 1u};
                    eng_call_abi4(NULL, base + ENG_SCENE_NODE_PAR_DISPATCH_OFFSET,
                                  (uint64_t)(uintptr_t)job, (uint64_t)(uintptr_t)rng, 0u, 1u);
                }
                did_par = 1;
            }
        }
        if (!did_par) {
            uint64_t p = engine_load_u64(node + 0x50u);
            while (p != engine_load_u64(node + 0x58u)) {
                const uint64_t child = engine_load_u64((const uint8_t *)(uintptr_t)p);
                const uint64_t vt = engine_load_u64((const uint8_t *)(uintptr_t)child);
                const uint64_t fn = engine_load_u64((const uint8_t *)(uintptr_t)(vt + 0x30u));
                eng_call_abi2(cpu, (uintptr_t)fn, child, (uint64_t)(uintptr_t)collector);
                p += 8u;
            }
        }
    }

    const uint64_t it_begin0 = engine_load_u64(node + 0x28u);
    const uint64_t it_end0 = engine_load_u64(node + 0x30u);
    if (it_end0 != it_begin0 &&
        (lo & engine_load_u32(node + 0xe0u)) != 0u &&
        (hi & engine_load_u32(node + 0xe4u)) != 0u) {
        const uint64_t cvt2 = engine_load_u64(collector);
        const uint64_t cfn20_b = engine_load_u64((const uint8_t *)(uintptr_t)(cvt2 + 0x20u));
        if ((uint8_t)eng_call_abi2(cpu, (uintptr_t)cfn20_b, (uint64_t)(uintptr_t)collector,
                                   (uint64_t)(uintptr_t)(node + 0x90u)) != 0u) {
            const uint64_t it_begin = engine_load_u64(node + 0x28u);
            const uint64_t it_end = engine_load_u64(node + 0x30u);
            const uint64_t n_items = (uint64_t)((int64_t)(it_end - it_begin) >> 3);
            for (uint64_t idx = 0u; idx < n_items; ++idx) {
                const uint64_t arr = engine_load_u64(node + 0x28u);
                const uint64_t slot_ptr = engine_load_u64((const uint8_t *)(uintptr_t)(arr + idx * 8u));
                const uint64_t item = engine_load_u64((const uint8_t *)(uintptr_t)slot_ptr);
                const uint64_t m = engine_load_u64((const uint8_t *)(uintptr_t)(item + 0x20u)) & mask;
                if ((uint32_t)m != 0u && (uint32_t)(m >> 32) != 0u) {
                    const uint64_t cvt3 = engine_load_u64(collector);
                    const uint64_t cfn58 = engine_load_u64((const uint8_t *)(uintptr_t)(cvt3 + 0x58u));
                    eng_call_abi2(cpu, (uintptr_t)cfn58, (uint64_t)(uintptr_t)collector, item);
                }
            }
            const uint64_t cvt4 = engine_load_u64(collector);
            const uint64_t cfn28_in = engine_load_u64((const uint8_t *)(uintptr_t)(cvt4 + 0x28u));
            eng_call_abi1(cpu, (uintptr_t)cfn28_in, (uint64_t)(uintptr_t)collector);
        }
    }

    const uint64_t cvt5 = engine_load_u64(collector);
    const uint64_t cfn28_out = engine_load_u64((const uint8_t *)(uintptr_t)(cvt5 + 0x28u));
    eng_call_abi1(cpu, (uintptr_t)cfn28_out, (uint64_t)(uintptr_t)collector);
}

static ABI void native_scene_node_collect(void *node, void *collector) {
    atomic_fetch_add_explicit(&g_scene_node_collect_calls, 1u, memory_order_relaxed);
    scene_node_collect_core(NULL, (uint8_t *)node, (uint8_t *)collector);
}

static void native_scene_node_collect_rc(BbCpu *cpu) {
    BbGuestRegs *r = bbcpu_rc_regs(cpu);
    bbcpu_note_native_call_cpu(cpu);
    atomic_fetch_add_explicit(&g_scene_node_collect_calls, 1u, memory_order_relaxed);
    scene_node_collect_core(cpu,
                            (uint8_t *)(uintptr_t)r->r[7],
                            (uint8_t *)(uintptr_t)r->r[6]);
    r->rip = engine_pop_ret_rc(r);
}

/* The wide length fingerprint includes its five relative jump targets. */
static const struct {
    uint32_t offset, size;
    uint64_t hash;
    const void *native_fn;
    BbNativeRc rc_fn;
} engine_extra[] = {
    {0xb75740, 1283, 0x501093c7662a8a71ull, (const void *)native_pack_fx, native_pack_fx_rc},
    {0x287cb70, 275, 0xf56d640666a6ac3ull, (const void *)native_eval_lut, native_eval_lut_rc},
    {0x20e2dc0, 552, 0x61b5e597ed5abee5ull, (const void *)native_wide_len, native_wide_len_rc},
    {0x20e2b90, 557, 0xc04de950ad6c6774ull, (const void *)native_wide_mb, native_wide_mb_rc},
    {0x20e88c0, 246, 0xd374046052c2b83dull, (const void *)native_utf16, native_utf16_rc},
    {0xe4b060, 31, 0x27fdcdd3c09c4dccull, (const void *)native_set_vectors, native_set_vectors_rc},
    {0x20e6c70, 641, 0x41eca443afce593eull, (const void *)native_format_int, native_format_int_rc},
    {0x2088900, 1000, 0x78985f4a76648f58ull, (const void *)native_biheap_free, native_biheap_free_rc},
    {0x12e82f0, 233, 0x3ea864f3ca13facbull, (const void *)native_collect_ids, native_collect_ids_rc},
    {0x12ec380, 280, 0xddf5f83bf8a81bcull, (const void *)native_eval_events, native_eval_events_rc},
    {0x191a440, 244, 0x81a45743104f8dcdull, (const void *)native_find_chr, native_find_chr_rc},
    {0x20e59f0, 2232, 0x3b5a537cef5d55a6ull, (const void *)native_vsnwprintf, native_vsnwprintf_rc},
    {0x219fcf0, 7286, 0x49d192a6574510e5ull, (const void *)native_gx_commit_pending_state, native_gx_commit_pending_state_rc},
    {0x401f0, 412, 0xecd361180759cd8aull, (const void *)native_sf_read_bits, native_sf_read_bits_rc},
    {0x3ec10, 196, 0x30cad830a8512461ull, (const void *)native_sf_read_uint, native_sf_read_uint_rc},
    {0x221eaa0, 732, 0x734612a96d449969ull, (const void *)native_hash2_1c8, native_hash2_1c8_rc},
    {0x2236c40, 732, 0x4283810a1b0ec9e2ull, (const void *)native_hash2_128, native_hash2_128_rc},
    {0x219e740, 255, 0xf51ea0a4cdd61630ull, (const void *)native_gx_gamma_lut, native_gx_gamma_lut_rc},
    {0x23ee1e0, 335, 0x9e6cf326ed392a7full, (const void *)native_sf_gc_release, native_sf_gc_release_rc},
    {ENG_DRAW_MODEL_OFFSET, ENG_DRAW_MODEL_SIZE, ENG_DRAW_MODEL_FNV1A, (const void *)native_draw_model, native_draw_model_rc},
    {ENG_MAT_APPLY_OFFSET, ENG_MAT_APPLY_SIZE, ENG_MAT_APPLY_FNV1A, (const void *)native_mat_apply, native_mat_apply_rc},
    {ENG_DRAW_MESH_OFFSET, ENG_DRAW_MESH_SIZE, ENG_DRAW_MESH_FNV1A, (const void *)native_draw_mesh, native_draw_mesh_rc},
    {ENG_SET_DOMAIN_TEX_OFFSET, ENG_SET_DOMAIN_TEX_SIZE, ENG_SET_DOMAIN_TEX_FNV1A, (const void *)native_set_domain_textures, native_set_domain_textures_rc},
    {ENG_MAT_TEX_APPLY_OV_OFFSET, ENG_MAT_TEX_APPLY_OV_SIZE, ENG_MAT_TEX_APPLY_OV_FNV1A, (const void *)native_mat_tex_override, native_mat_tex_override_rc},
    {ENG_MAT_TEX_APPLY_OFFSET, ENG_MAT_TEX_APPLY_SIZE, ENG_MAT_TEX_APPLY_FNV1A, (const void *)native_mat_tex_bind, native_mat_tex_bind_rc},
    {ENG_SCENE_NODE_COLLECT_OFFSET, ENG_SCENE_NODE_COLLECT_SIZE, ENG_SCENE_NODE_COLLECT_FNV1A, (const void *)native_scene_node_collect, native_scene_node_collect_rc},
};
enum { ENG_EXTRA_COUNT = sizeof(engine_extra) / sizeof(engine_extra[0]) };

static int engine_install_one(uint64_t image_base, uint32_t offset, uint32_t size,
                              uint64_t expected_hash, const void *native_fn, BbNativeRc rc_fn) {
    if (!engine_verify_hash(image_base, offset, size, expected_hash)) return 0;
    bbcpu_set_native(image_base + offset, native_fn);
    bbcpu_set_native_rc(image_base + offset, rc_fn);
    bbcpu_recomp_exclude(image_base + offset, size);
    return 1;
}

static int engine_native_enabled(void) {
    if (!bbcpu_enabled()) return 0;
    const char *env = getenv("BB_NATIVE_ENGINE");
    return !(env && *env == '0');
}

void runtime_engine_native_load(uint64_t image_base) {
    if (!engine_native_enabled()) return;
    g_engine_image_base = image_base;

    const int uc = engine_install_one(image_base, ENG_UPLOAD_CONST_OFFSET, ENG_UPLOAD_CONST_SIZE,
                                      ENG_UPLOAD_CONST_FNV1A,
                                      (const void *)native_upload_constants,
                                      native_upload_constants_rc);
    g_has_upload_const = uc;
    g_direct_upload_memcpy = uc;
    const int yf = engine_install_one(image_base, ENG_YEBIS_FACTOR_OFFSET, ENG_YEBIS_FACTOR_SIZE,
                                      ENG_YEBIS_FACTOR_FNV1A,
                                      (const void *)native_yebis_factor,
                                      native_yebis_factor_rc);
    g_has_yebis_factor = yf;
    const int yw = engine_install_one(image_base, ENG_YEBIS_WRAP_OFFSET, ENG_YEBIS_WRAP_SIZE,
                                      ENG_YEBIS_WRAP_FNV1A,
                                      (const void *)native_yebis_wrap,
                                      native_yebis_wrap_rc);
    const int ft = engine_install_one(image_base, ENG_FRUSTUM_TEST_OFFSET, ENG_FRUSTUM_TEST_SIZE,
                                      ENG_FRUSTUM_TEST_FNV1A,
                                      (const void *)native_frustum_test_plane,
                                      native_frustum_test_plane_rc);
    const int mat_helper_ok = engine_verify_hash(image_base, ENG_MAT_APPLY_TEX_ONE_OFFSET,
                                                 ENG_MAT_APPLY_TEX_ONE_SIZE,
                                                 ENG_MAT_APPLY_TEX_ONE_FNV1A);
    const int mt = mat_helper_ok
        ? engine_install_one(image_base, ENG_MAT_APPLY_TEX_OFFSET, ENG_MAT_APPLY_TEX_SIZE,
                             ENG_MAT_APPLY_TEX_FNV1A,
                             (const void *)native_mat_apply_textures,
                             native_mat_apply_textures_rc)
        : 0;
    const int cb = engine_install_one(image_base, ENG_UPDATE_CB_OFFSET, ENG_UPDATE_CB_SIZE,
                                      ENG_UPDATE_CB_FNV1A,
                                      (const void *)native_update_const_buf,
                                      native_update_const_buf_rc);
    g_has_update_cb = cb;
    const int omi = engine_install_one(image_base, ENG_OCC_MARK_INVIS_OFFSET,
                                       ENG_OCC_MARK_INVIS_SIZE, ENG_OCC_MARK_INVIS_FNV1A,
                                       (const void *)native_occ_mark_invis,
                                       native_occ_mark_invis_rc);
    const int occ_helpers_ok =
        omi &&
        engine_verify_hash(image_base, ENG_OCC_MARK_VIS_OFFSET, ENG_OCC_MARK_VIS_SIZE,
                           ENG_OCC_MARK_VIS_FNV1A) &&
        engine_verify_hash(image_base, ENG_OCC_MARK_STATE6_OFFSET, ENG_OCC_MARK_STATE6_SIZE,
                           ENG_OCC_MARK_STATE6_FNV1A) &&
        engine_verify_hash(image_base, ENG_OCC_PUSH_BACK_OFFSET, ENG_OCC_PUSH_BACK_SIZE,
                           ENG_OCC_PUSH_BACK_FNV1A);
    const int oup = occ_helpers_ok
        ? engine_install_one(image_base, ENG_OCC_UPDATE_OFFSET, ENG_OCC_UPDATE_SIZE,
                             ENG_OCC_UPDATE_FNV1A,
                             (const void *)native_occ_update_query_state,
                             native_occ_update_query_state_rc)
        : 0;

    uint32_t lerp_mask = 0u;
    if (engine_verify_hash(image_base, ENG_LERP_F32_OFFSET, ENG_LERP_F32_SIZE, ENG_LERP_F32_FNV1A))
        lerp_mask |= (1u << 0);
    if (engine_verify_hash(image_base, ENG_LERP_F4_OFFSET, ENG_LERP_F4_SIZE, ENG_LERP_F4_FNV1A))
        lerp_mask |= (1u << 1);
    if (engine_verify_hash(image_base, ENG_LERP_U32_OFFSET, ENG_LERP_U32_SIZE, ENG_LERP_U32_FNV1A))
        lerp_mask |= (1u << 2);
    if (engine_verify_hash(image_base, ENG_LERP_U8_COPY_OFFSET, ENG_LERP_U8_COPY_SIZE, ENG_LERP_U8_COPY_FNV1A))
        lerp_mask |= (1u << 3);
    if (engine_verify_hash(image_base, ENG_LERP_I32_OFFSET, ENG_LERP_I32_SIZE, ENG_LERP_I32_FNV1A))
        lerp_mask |= (1u << 4);
    if (engine_verify_hash(image_base, ENG_LERP_U8_OFFSET, ENG_LERP_U8_SIZE, ENG_LERP_U8_FNV1A))
        lerp_mask |= (1u << 5);
    if (engine_verify_hash(image_base, ENG_LERP_I16_OFFSET, ENG_LERP_I16_SIZE, ENG_LERP_I16_FNV1A))
        lerp_mask |= (1u << 6);
    g_gparam_lerp_mask = lerp_mask;

    const int gparam_helper_ok = engine_verify_hash(image_base, ENG_GPARAM_ARRAY_HELPER_OFFSET,
                                                    ENG_GPARAM_ARRAY_HELPER_SIZE,
                                                    ENG_GPARAM_ARRAY_HELPER_FNV1A);
    const int gbw = gparam_helper_ok
        ? engine_install_one(image_base, ENG_GPARAM_BLEND_OFFSET, ENG_GPARAM_BLEND_SIZE,
                             ENG_GPARAM_BLEND_FNV1A,
                             (const void *)native_gparam_blend_worker,
                             native_gparam_blend_worker_rc)
        : 0;
    const int ab = engine_install_one(image_base, ENG_ALLOC_BUCKET_OFFSET, ENG_ALLOC_BUCKET_SIZE,
                                      ENG_ALLOC_BUCKET_FNV1A,
                                      (const void *)native_alloc_bucket,
                                      native_alloc_bucket_rc);
    g_has_alloc_bucket = ab;
    const int fa = engine_install_one(image_base, ENG_FRUSTUM_AABB_OFFSET, ENG_FRUSTUM_AABB_SIZE,
                                      ENG_FRUSTUM_AABB_FNV1A,
                                      (const void *)native_frustum_test_aabb,
                                      native_frustum_test_aabb_rc);
    const int gl = engine_install_one(image_base, ENG_GPARAM_LOOKUP_OFFSET, ENG_GPARAM_LOOKUP_SIZE,
                                      ENG_GPARAM_LOOKUP_FNV1A,
                                      (const void *)native_gparam_table_lookup,
                                      native_gparam_table_lookup_rc);
    const int cs = engine_install_one(image_base, ENG_CULL_SPHERE_OFFSET, ENG_CULL_SPHERE_SIZE,
                                      ENG_CULL_SPHERE_FNV1A,
                                      (const void *)native_cull_volume_test_sphere,
                                      native_cull_volume_test_sphere_rc);
    const int cbv = engine_install_one(image_base, ENG_CULL_BOX_OFFSET, ENG_CULL_BOX_SIZE,
                                       ENG_CULL_BOX_FNV1A,
                                       (const void *)native_cull_volume_test_box,
                                       native_cull_volume_test_box_rc);
    const int plu_helper_ok = engine_verify_hash(image_base, ENG_PARAM_GET_U32_OFFSET,
                                                 ENG_PARAM_GET_U32_SIZE,
                                                 ENG_PARAM_GET_U32_FNV1A);
    const int plu = plu_helper_ok
        ? engine_install_one(image_base, ENG_PARAM_LOOKUP_U32_OFFSET, ENG_PARAM_LOOKUP_U32_SIZE,
                             ENG_PARAM_LOOKUP_U32_FNV1A,
                             (const void *)native_param_lookup_u32,
                             native_param_lookup_u32_rc)
        : 0;
    const int plp_helper_ok = engine_verify_hash(image_base, ENG_PARAM_GET_PTR3_OFFSET,
                                                 ENG_PARAM_GET_PTR3_SIZE,
                                                 ENG_PARAM_GET_PTR3_FNV1A);
    const int plp = plp_helper_ok
        ? engine_install_one(image_base, ENG_PARAM_LOOKUP_PTR3_OFFSET, ENG_PARAM_LOOKUP_PTR3_SIZE,
                             ENG_PARAM_LOOKUP_PTR3_FNV1A,
                             (const void *)native_param_lookup_ptr3,
                             native_param_lookup_ptr3_rc)
        : 0;
    const int rne = engine_install_one(image_base, ENG_FD4_RESNAME_EQUALS_OFFSET,
                                       ENG_FD4_RESNAME_EQUALS_SIZE, ENG_FD4_RESNAME_EQUALS_FNV1A,
                                       (const void *)native_fd4_resname_equals,
                                       native_fd4_resname_equals_rc);
    const int rrf = rne
        ? engine_install_one(image_base, ENG_FD4_RESREPO_FIND_OFFSET,
                             ENG_FD4_RESREPO_FIND_SIZE, ENG_FD4_RESREPO_FIND_FNV1A,
                             (const void *)native_fd4_resrepo_find,
                             native_fd4_resrepo_find_rc)
        : 0;
    const int efg = engine_install_one(image_base, ENG_EVENT_FLAG_GET_OFFSET,
                                       ENG_EVENT_FLAG_GET_SIZE, ENG_EVENT_FLAG_GET_FNV1A,
                                       (const void *)native_event_flag_get,
                                       native_event_flag_get_rc);
    const int hs13 = engine_install_one(image_base, ENG_HASHSET13_SCAN_OFFSET,
                                        ENG_HASHSET13_SCAN_SIZE, ENG_HASHSET13_SCAN_FNV1A,
                                        (const void *)native_hashset13_scan,
                                        native_hashset13_scan_rc);
    const int spt = engine_install_one(image_base, ENG_SET_PIXEL_TEX_OFFSET,
                                       ENG_SET_PIXEL_TEX_SIZE, ENG_SET_PIXEL_TEX_FNV1A,
                                       (const void *)native_set_pixel_textures,
                                       native_set_pixel_textures_rc);
    g_has_set_pixel_tex = spt;
    const int spc = engine_install_one(image_base, ENG_SET_PIXEL_CB_OFFSET,
                                       ENG_SET_PIXEL_CB_SIZE, ENG_SET_PIXEL_CB_FNV1A,
                                       (const void *)native_set_pixel_cb,
                                       native_set_pixel_cb_rc);
    g_has_set_pixel_cb = spc;
    const int sdc = engine_install_one(image_base, ENG_SET_DOMAIN_CB_OFFSET,
                                       ENG_SET_DOMAIN_CB_SIZE, ENG_SET_DOMAIN_CB_FNV1A,
                                       (const void *)native_set_domain_cb,
                                       native_set_domain_cb_rc);
    g_has_set_domain_cb = sdc;
    const int svc = engine_install_one(image_base, ENG_SET_VERTEX_CB_OFFSET,
                                       ENG_SET_VERTEX_CB_SIZE, ENG_SET_VERTEX_CB_FNV1A,
                                       (const void *)native_set_vertex_cb,
                                       native_set_vertex_cb_rc);
    const int ao = engine_install_one(image_base, ENG_AABB_OBB_INTERSECT_OFFSET,
                                      ENG_AABB_OBB_INTERSECT_SIZE, ENG_AABB_OBB_INTERSECT_FNV1A,
                                      (const void *)native_aabb_obb_intersect,
                                      native_aabb_obb_intersect_rc);
    const int dha = engine_install_one(image_base, ENG_DLHEAP_ALLOC_OFFSET,
                                       ENG_DLHEAP_ALLOC_SIZE, ENG_DLHEAP_ALLOC_FNV1A,
                                       (const void *)native_dlheap_alloc,
                                       native_dlheap_alloc_rc);
    const int dhf = engine_install_one(image_base, ENG_DLHEAP_FREE_OFFSET,
                                       ENG_DLHEAP_FREE_SIZE, ENG_DLHEAP_FREE_FNV1A,
                                       (const void *)native_dlheap_free,
                                       native_dlheap_free_rc);
    const int dhaa = engine_install_one(image_base, ENG_DLHEAP_ALLOC_ALIGNED_OFFSET,
                                        ENG_DLHEAP_ALLOC_ALIGNED_SIZE,
                                        ENG_DLHEAP_ALLOC_ALIGNED_FNV1A,
                                        (const void *)native_dlheap_alloc_aligned,
                                        native_dlheap_alloc_aligned_rc);
    const int s16 = engine_install_one(image_base, ENG_STD_SORT_PAIR16_OFFSET,
                                       ENG_STD_SORT_PAIR16_SIZE, ENG_STD_SORT_PAIR16_FNV1A,
                                       (const void *)native_std_sort_pair16,
                                       native_std_sort_pair16_rc);
    const int mi = engine_install_one(image_base, ENG_MUTEX_IS_INIT_OFFSET,
                                      ENG_MUTEX_IS_INIT_SIZE, ENG_MUTEX_IS_INIT_FNV1A,
                                      (const void *)native_mutex_is_init,
                                      native_mutex_is_init_rc);
    g_has_mutex_is_init = mi;
    const int r0 = engine_install_one(image_base, ENG_RET0_LEAF_OFFSET,
                                      ENG_RET0_LEAF_SIZE, ENG_RET0_LEAF_FNV1A,
                                      (const void *)native_ret0_leaf,
                                      native_ret0_leaf_rc);
    g_has_ret0_leaf = r0;
    const int np = engine_install_one(image_base, ENG_NOP_LEAF_OFFSET,
                                      ENG_NOP_LEAF_SIZE, ENG_NOP_LEAF_FNV1A,
                                      (const void *)native_nop_leaf,
                                      native_nop_leaf_rc);
    g_has_nop_leaf = np;

    g_host_mutex_lock = (EngSyncFn)runtime_mutex_resolve("9UK1vLZQft4#p#J");
    g_host_mutex_unlock = (EngSyncFn)runtime_mutex_resolve("tn3VlD0hG60#p#J");
    g_host_rw_rdlock = (EngSyncFn)runtime_rwlock_resolve("Ox9i0c7L5w0#p#J");
    g_host_rw_unlock = (EngSyncFn)runtime_rwlock_resolve("+L98PIbGttk#p#J");

    const int vb_helpers_ok =
        engine_verify_hash(image_base, ENG_GNM_GET_BASE_OFFSET, ENG_GNM_GET_BASE_SIZE,
                           ENG_GNM_GET_BASE_FNV1A) &&
        engine_verify_hash(image_base, ENG_GNM_SET_BASE_OFFSET, ENG_GNM_SET_BASE_SIZE,
                           ENG_GNM_SET_BASE_FNV1A) &&
        engine_verify_hash(image_base, ENG_GNM_SET_STRIDE_OFFSET, ENG_GNM_SET_STRIDE_SIZE,
                           ENG_GNM_SET_STRIDE_FNV1A) &&
        engine_verify_hash(image_base, ENG_GNM_SET_NUM_ELEM_OFFSET, ENG_GNM_SET_NUM_ELEM_SIZE,
                           ENG_GNM_SET_NUM_ELEM_FNV1A) &&
        engine_verify_hash(image_base, ENG_GNM_SET_MEM_TYPE_OFFSET, ENG_GNM_SET_MEM_TYPE_SIZE,
                           ENG_GNM_SET_MEM_TYPE_FNV1A);
    const int cvb = vb_helpers_ok
        ? engine_install_one(image_base, ENG_COMMIT_VB_OFFSET, ENG_COMMIT_VB_SIZE,
                             ENG_COMMIT_VB_FNV1A,
                             (const void *)native_commit_vertex_buffers,
                             native_commit_vertex_buffers_rc)
        : 0;
    const int lml = engine_install_one(image_base, ENG_LIGHT_MUTEX_LOCK_OFFSET,
                                       ENG_LIGHT_MUTEX_LOCK_SIZE, ENG_LIGHT_MUTEX_LOCK_FNV1A,
                                       (const void *)native_light_mutex_lock,
                                       native_light_mutex_lock_rc);
    const int lmu = engine_install_one(image_base, ENG_LIGHT_MUTEX_UNLOCK_OFFSET,
                                       ENG_LIGHT_MUTEX_UNLOCK_SIZE, ENG_LIGHT_MUTEX_UNLOCK_FNV1A,
                                       (const void *)native_light_mutex_unlock,
                                       native_light_mutex_unlock_rc);
    const int mhx = engine_install_one(image_base, ENG_MAT_HAS_X_OFFSET, ENG_MAT_HAS_X_SIZE,
                                       ENG_MAT_HAS_X_FNV1A,
                                       (const void *)native_mat_has_x, native_mat_has_x_rc);
    g_has_mat_has_x = mhx;
    const int men = engine_install_one(image_base, ENG_MAT_END_OFFSET, ENG_MAT_END_SIZE,
                                       ENG_MAT_END_FNV1A,
                                       (const void *)native_mat_end, native_mat_end_rc);
    g_has_heap_mgr_fast =
        engine_verify_hash(image_base, 0x207bc01u, 0x07u, ENG_HEAP_MGR_S1_FNV1A) &&
        engine_verify_hash(image_base, 0x207bdaeu, 0x0eu, ENG_HEAP_MGR_S2_FNV1A) &&
        engine_verify_hash(image_base, 0x207bfc5u, 0x12u, ENG_HEAP_MGR_S3_FNV1A);
    const int hop = engine_install_one_pair(image_base, ENG_HEAP_OF_PTR_OFFSET,
                                            ENG_HEAP_OF_PTR_SIZE,
                                            ENG_HEAP_OF_PTR_FNV1A_RAW,
                                            ENG_HEAP_OF_PTR_FNV1A_PATCHED,
                                            (const void *)native_heap_of_pointer,
                                            native_heap_of_pointer_rc);
    const int rmf = engine_install_one(image_base, ENG_RES_MAP_FIND_OFFSET,
                                       ENG_RES_MAP_FIND_SIZE, ENG_RES_MAP_FIND_FNV1A,
                                       (const void *)native_res_map_find,
                                       native_res_map_find_rc);
    const int bgs = engine_install_one(image_base, ENG_BIND_GFX_STAGE_OFFSET,
                                       ENG_BIND_GFX_STAGE_SIZE, ENG_BIND_GFX_STAGE_FNV1A,
                                       (const void *)native_bind_gfx_stage,
                                       native_bind_gfx_stage_rc);
    const int zcl = engine_install_one(image_base, ENG_ZERO_CLEAR_OFFSET, ENG_ZERO_CLEAR_SIZE,
                                       ENG_ZERO_CLEAR_FNV1A,
                                       (const void *)native_zero_clear, native_zero_clear_rc);
    g_has_fmt_bytes = engine_verify_hash(image_base, ENG_FMT_BYTES_OFFSET, ENG_FMT_BYTES_SIZE,
                                         ENG_FMT_BYTES_FNV1A);
    const int acc = engine_install_one(image_base, ENG_APPLY_CLEAR_COLORS_OFFSET,
                                       ENG_APPLY_CLEAR_COLORS_SIZE,
                                       ENG_APPLY_CLEAR_COLORS_FNV1A,
                                       (const void *)native_apply_clear_colors,
                                       native_apply_clear_colors_rc);
    const int lfq = engine_install_one(image_base, ENG_LIST_FLAG_QUERY_OFFSET,
                                       ENG_LIST_FLAG_QUERY_SIZE, ENG_LIST_FLAG_QUERY_FNV1A,
                                       (const void *)native_list_flag_query,
                                       native_list_flag_query_rc);
    const int v88 = engine_install_one(image_base, ENG_VEC88_FIND_OFFSET, ENG_VEC88_FIND_SIZE,
                                       ENG_VEC88_FIND_FNV1A,
                                       (const void *)native_vec88_find, native_vec88_find_rc);
    const int vsw = engine_install_one(image_base, ENG_VSNPRINTF_WIDE_OFFSET,
                                       ENG_VSNPRINTF_WIDE_SIZE, ENG_VSNPRINTF_WIDE_FNV1A,
                                       (const void *)native_vsnprintf_wide,
                                       native_vsnprintf_wide_rc);
    const int mwl = engine_install_one(image_base, ENG_MB_TO_WIDE_LEN_OFFSET,
                                       ENG_MB_TO_WIDE_LEN_SIZE, ENG_MB_TO_WIDE_LEN_FNV1A,
                                       (const void *)native_mb_to_wide_len,
                                       native_mb_to_wide_len_rc);

    g_has_mat_leaf_21c5860 = engine_verify_hash(
        image_base, ENG_MAT_LEAF_21C5860_OFFSET, ENG_MAT_LEAF_21C5860_SIZE,
        ENG_MAT_LEAF_21C5860_FNV1A);
    g_has_mat_leaf_e4b0a0 = engine_verify_hash(
        image_base, ENG_MAT_LEAF_E4B0A0_OFFSET, ENG_MAT_LEAF_E4B0A0_SIZE,
        ENG_MAT_LEAF_E4B0A0_FNV1A);
    g_has_mat_leaf_21c4250 = engine_verify_hash(
        image_base, ENG_MAT_LEAF_21C4250_OFFSET, ENG_MAT_LEAF_21C4250_SIZE,
        ENG_MAT_LEAF_21C4250_FNV1A);
    g_has_mat_leaf_229cab0 = engine_verify_hash(
        image_base, ENG_MAT_LEAF_229CAB0_OFFSET, ENG_MAT_LEAF_229CAB0_SIZE,
        ENG_MAT_LEAF_229CAB0_FNV1A);
    g_has_mat_leaf_edf990 = engine_verify_hash(
        image_base, ENG_MAT_LEAF_EDF990_OFFSET, ENG_MAT_LEAF_EDF990_SIZE,
        ENG_MAT_LEAF_EDF990_FNV1A);
    g_has_wrap_getter_a = engine_verify_hash(
        image_base, ENG_WRAP_GETTER_A_OFFSET, ENG_WRAP_GETTER_A_SIZE,
        ENG_WRAP_GETTER_A_FNV1A);
    g_has_wrap_getter_b = engine_verify_hash(
        image_base, ENG_WRAP_GETTER_B_OFFSET, ENG_WRAP_GETTER_B_SIZE,
        ENG_WRAP_GETTER_B_FNV1A);
    g_has_set_domain_tex = 0;
    g_has_draw_mesh = 0;

    int extra = 0;
    for (int i = 0; i < ENG_EXTRA_COUNT; ++i) {
        if (engine_extra[i].offset == 0x12e82f0 &&
            (!engine_verify_hash(image_base, 0xf5b900, 25, 0xe041dec39d06708cull) ||
             !engine_verify_hash(image_base, 0xf5b920, 41, 0x74d10cb7c169aa41ull))) {
            printf("Engine native: unexpected ID getter, left collector to the game\n");
            continue;
        }
        if (engine_extra[i].offset == ENG_DRAW_MESH_OFFSET && !draw_mesh_allowed()) {
            printf("Engine native: drawMesh (0x21d0640) skipped due to render boundary/census env\n");
            continue;
        }
        if (engine_install_one(image_base, engine_extra[i].offset, engine_extra[i].size,
                               engine_extra[i].hash, engine_extra[i].native_fn, engine_extra[i].rc_fn)) {
            ++extra;
            if (engine_extra[i].offset == ENG_DRAW_MESH_OFFSET) g_has_draw_mesh = 1;
            if (engine_extra[i].offset == ENG_SET_DOMAIN_TEX_OFFSET) g_has_set_domain_tex = 1;
        } else {
            printf("Engine native: unexpected code at 0x%x, left to the game\n", engine_extra[i].offset);
        }
    }

    if (!uc) printf("Engine native: unexpected uploadConstants (0x26adb90), left to the game\n");
    if (!yw) printf("Engine native: unexpected yebisWrap (0xbb2dc0), left to the game\n");
    if (!yf) printf("Engine native: unexpected yebisFactor (0xbdbe90), left to the game\n");
    if (!ft) printf("Engine native: unexpected frustumTestPlane (0xe4a6b0), left to the game\n");
    if (!mt) {
        printf("Engine native: unexpected matApplyTextures (0xeddff0%s), left to the game\n",
               mat_helper_ok ? "" : "/helper 0xedfb60");
    }
    if (!cb) printf("Engine native: unexpected updateConstBuf (0x2168a20), left to the game\n");
    if (!omi) printf("Engine native: unexpected occMarkChildrenInvis (0x2288250), left to the game\n");
    if (!oup) {
        printf("Engine native: unexpected occUpdateQueryState (0x2287920%s), left to the game\n",
               occ_helpers_ok ? "" : "/helper");
    }
    if (!gbw) {
        printf("Engine native: unexpected gparamBlendWorker (0x21880a0%s), left to the game\n",
               gparam_helper_ok ? "" : "/helper 0xe43610");
    } else if (lerp_mask != 0x7fu) {
        printf("Engine native: gparamBlendWorker lerp mask 0x%02x (unverified targets fall back)\n",
               lerp_mask);
    }
    if (!ab) printf("Engine native: unexpected allocBucket (0x26addc0), left to the game\n");
    if (!fa) printf("Engine native: unexpected frustumTestAABB (0x22928a0), left to the game\n");
    if (!gl) printf("Engine native: unexpected gparamTableLookup (0x22e7140), left to the game\n");
    if (!cs) printf("Engine native: unexpected cullVolumeTestSphere (0xec9ec0), left to the game\n");
    if (!cbv) printf("Engine native: unexpected cullVolumeTestBox (0xec9000), left to the game\n");
    if (!plu) {
        printf("Engine native: unexpected paramLookupU32 (0x2712bb0%s), left to the game\n",
               plu_helper_ok ? "" : "/tail 0x2714040");
    }
    if (!plp) {
        printf("Engine native: unexpected paramLookupPtr3 (0x2712ac0%s), left to the game\n",
               plp_helper_ok ? "" : "/tail 0x2713f70");
    }
    if (!rne) printf("Engine native: unexpected fd4ResNameEquals (0x29b46f0), left to the game\n");
    if (!rrf) {
        printf("Engine native: unexpected fd4ResRepoFind (0xfe68f0%s), left to the game\n",
               rne ? "" : "/helper 0x29b46f0");
    }
    if (!efg) printf("Engine native: unexpected eventFlagGet (0x1399bf0), left to the game\n");
    if (!hs13) printf("Engine native: unexpected hashset13Scan (0x227b120), left to the game\n");
    if (!spt) printf("Engine native: unexpected setPixelTextures (0x21692e0), left to the game\n");
    if (!spc) printf("Engine native: unexpected setPixelCB (0x2169370), left to the game\n");
    if (!sdc) printf("Engine native: unexpected setDomainCB (0x2168ff0), left to the game\n");
    if (!svc) printf("Engine native: unexpected setVertexCB (0x2168d90), left to the game\n");
    if (!ao) printf("Engine native: unexpected intersectAABB_OBB (0x20afb90), left to the game\n");
    if (!dha) printf("Engine native: unexpected dlHeapAlloc (0x2085730), left to the game\n");
    if (!dhf) printf("Engine native: unexpected dlHeapFree (0x20858a0), left to the game\n");
    if (!dhaa) printf("Engine native: unexpected dlHeapAllocAligned (0x2085a60), left to the game\n");
    if (!s16) printf("Engine native: unexpected stdSortPair16 (0x20bc120), left to the game\n");
    if (!mi) printf("Engine native: unexpected mutexIsInit (0x207ee80), left to the game\n");
    if (!r0) printf("Engine native: unexpected ret0Leaf (0x292a920), left to the game\n");
    if (!np) printf("Engine native: unexpected nopLeaf (0x292a8e0), left to the game\n");
    if (!cvb) {
        printf("Engine native: unexpected commitVertexBuffers (0x26cfcf0%s), left to the game\n",
               vb_helpers_ok ? "" : "/helper");
    }
    if (!lml) printf("Engine native: unexpected lightMutexLock (0x207ee90), left to the game\n");
    if (!lmu) printf("Engine native: unexpected lightMutexUnlock (0x207f070), left to the game\n");
    if (!mhx) printf("Engine native: unexpected matHasX (0x21c4200), left to the game\n");
    if (!men) printf("Engine native: unexpected matEnd (0x21c41a0), left to the game\n");
    if (!hop) printf("Engine native: unexpected heapOfPointer (0x207b720), left to the game\n");
    if (!rmf) printf("Engine native: unexpected resMapFind (0x26ae840), left to the game\n");
    if (!bgs) printf("Engine native: unexpected bindGraphicsStage (0x26d04e0), left to the game\n");
    if (!zcl) printf("Engine native: unexpected zeroClear (0x268f210), left to the game\n");
    if (!acc) printf("Engine native: unexpected applyClearColors (0x26d1f80), left to the game\n");
    if (!lfq) printf("Engine native: unexpected listFlagQuery (0x12ec5a0), left to the game\n");
    if (!v88) printf("Engine native: unexpected vec88Find (0x0f89b60), left to the game\n");
    if (!vsw) printf("Engine native: unexpected vsnprintfWide (0x20e77f0), left to the game\n");
    if (!mwl) printf("Engine native: unexpected mbToWideLen (0x20e2ff0), left to the game\n");

    const int total = uc + yw + yf + ft + mt + cb + omi + oup + gbw + ab + fa + gl + cs +
                      cbv + plu + plp + rne + rrf + efg + hs13 + spt + spc + sdc + svc + ao +
                      dha + dhf + dhaa + s16 + mi + r0 + np + cvb + lml + lmu + mhx + men +
                      hop + rmf + bgs + zcl + acc + lfq + v88 + vsw + mwl + extra;
    if (total > 0) {
        g_engine_enabled = 1;
        printf("Engine native: %d of %d kernels enabled "
               "(uploadConstants=%d, yebisWrap=%d, yebisFactor=%d, frustumTestPlane=%d, "
               "matApplyTextures=%d, updateConstBuf=%d, occMarkChildrenInvis=%d, "
               "occUpdateQueryState=%d, gparamBlendWorker=%d[lerp=0x%02x], allocBucket=%d, "
               "frustumTestAABB=%d, gparamTableLookup=%d, cullVolumeTestSphere=%d, "
               "cullVolumeTestBox=%d, paramLookupU32=%d, paramLookupPtr3=%d, "
               "resNameEq=%d, resRepoFind=%d, eventFlag=%d, hashset13=%d, "
               "setTex=%d, setCB=%d/%d/%d, aabbObb=%d, "
               "dlHeap=%d/%d/%d, sort16=%d, mutexInit=%d, ret0=%d, nop=%d, "
               "commitVB=%d, lightMutex=%d/%d, matHasX=%d, matEnd=%d, heapOfPtr=%d[fast=%d], "
               "resMapFind=%d, bindStage=%d, zeroClear=%d, applyClear=%d[fmt=%d], "
               "listFlag=%d, vec88Find=%d, vsnprintfW=%d, mbWideLen=%d; "
               "0x1d6f9d0/0x21c8c50 left to recomp)\n",
               total, 46 + ENG_EXTRA_COUNT, uc, yw, yf, ft, mt, cb, omi, oup, gbw, lerp_mask, ab, fa, gl, cs,
               cbv, plu, plp, rne, rrf, efg, hs13, spt, spc, sdc, svc, ao,
               dha, dhf, dhaa, s16, mi, r0, np, cvb, lml, lmu, mhx, men,
               hop, g_has_heap_mgr_fast, rmf, bgs, zcl, acc, g_has_fmt_bytes,
               lfq, v88, vsw, mwl);
    }
}

void runtime_engine_native_report(void) {
    if (!g_engine_enabled) return;
    const uint64_t uc = atomic_load_explicit(&g_upload_const_calls, memory_order_relaxed);
    const uint64_t yw = atomic_load_explicit(&g_yebis_wrap_calls, memory_order_relaxed);
    const uint64_t yf = atomic_load_explicit(&g_yebis_factor_calls, memory_order_relaxed);
    const uint64_t ft = atomic_load_explicit(&g_frustum_test_calls, memory_order_relaxed);
    const uint64_t mt = atomic_load_explicit(&g_mat_apply_tex_calls, memory_order_relaxed);
    const uint64_t cb = atomic_load_explicit(&g_update_cb_calls, memory_order_relaxed);
    const uint64_t omi = atomic_load_explicit(&g_occ_mark_invis_calls, memory_order_relaxed);
    const uint64_t oup = atomic_load_explicit(&g_occ_update_calls, memory_order_relaxed);
    const uint64_t gbw = atomic_load_explicit(&g_gparam_blend_calls, memory_order_relaxed);
    const uint64_t ab = atomic_load_explicit(&g_alloc_bucket_calls, memory_order_relaxed);
    const uint64_t fa = atomic_load_explicit(&g_frustum_aabb_calls, memory_order_relaxed);
    const uint64_t gl = atomic_load_explicit(&g_gparam_lookup_calls, memory_order_relaxed);
    const uint64_t cs = atomic_load_explicit(&g_cull_sphere_calls, memory_order_relaxed);
    const uint64_t cbv = atomic_load_explicit(&g_cull_box_calls, memory_order_relaxed);
    const uint64_t plu = atomic_load_explicit(&g_param_lookup_u32_calls, memory_order_relaxed);
    const uint64_t plp = atomic_load_explicit(&g_param_lookup_ptr3_calls, memory_order_relaxed);
    const uint64_t rne = atomic_load_explicit(&g_resname_equals_calls, memory_order_relaxed);
    const uint64_t rrf = atomic_load_explicit(&g_resrepo_find_calls, memory_order_relaxed);
    const uint64_t efg = atomic_load_explicit(&g_event_flag_get_calls, memory_order_relaxed);
    const uint64_t hs13 = atomic_load_explicit(&g_hashset13_scan_calls, memory_order_relaxed);
    const uint64_t spt = atomic_load_explicit(&g_set_pixel_tex_calls, memory_order_relaxed);
    const uint64_t spc = atomic_load_explicit(&g_set_pixel_cb_calls, memory_order_relaxed);
    const uint64_t sdc = atomic_load_explicit(&g_set_domain_cb_calls, memory_order_relaxed);
    const uint64_t svc = atomic_load_explicit(&g_set_vertex_cb_calls, memory_order_relaxed);
    const uint64_t ao = atomic_load_explicit(&g_aabb_obb_calls, memory_order_relaxed);
    const uint64_t dha = atomic_load_explicit(&g_dlheap_alloc_calls, memory_order_relaxed);
    const uint64_t dhf = atomic_load_explicit(&g_dlheap_free_calls, memory_order_relaxed);
    const uint64_t dhaa = atomic_load_explicit(&g_dlheap_alloc_aligned_calls, memory_order_relaxed);
    const uint64_t s16 = atomic_load_explicit(&g_std_sort_pair16_calls, memory_order_relaxed);
    const uint64_t mi = atomic_load_explicit(&g_mutex_is_init_calls, memory_order_relaxed);
    const uint64_t r0 = atomic_load_explicit(&g_ret0_leaf_calls, memory_order_relaxed);
    const uint64_t np = atomic_load_explicit(&g_nop_leaf_calls, memory_order_relaxed);
    const uint64_t cvb = atomic_load_explicit(&g_commit_vb_calls, memory_order_relaxed);
    const uint64_t lml = atomic_load_explicit(&g_lmutex_lock_calls, memory_order_relaxed);
    const uint64_t lmu = atomic_load_explicit(&g_lmutex_unlock_calls, memory_order_relaxed);
    const uint64_t mhx = atomic_load_explicit(&g_mat_has_x_calls, memory_order_relaxed);
    const uint64_t men = atomic_load_explicit(&g_mat_end_calls, memory_order_relaxed);
    const uint64_t hop = atomic_load_explicit(&g_heap_of_ptr_calls, memory_order_relaxed);
    const uint64_t rmf = atomic_load_explicit(&g_res_map_find_calls, memory_order_relaxed);
    const uint64_t bgs = atomic_load_explicit(&g_bind_gfx_stage_calls, memory_order_relaxed);
    const uint64_t zcl = atomic_load_explicit(&g_zero_clear_calls, memory_order_relaxed);
    const uint64_t acc = atomic_load_explicit(&g_apply_clear_colors_calls, memory_order_relaxed);
    const uint64_t lfq = atomic_load_explicit(&g_list_flag_query_calls, memory_order_relaxed);
    const uint64_t v88 = atomic_load_explicit(&g_vec88_find_calls, memory_order_relaxed);
    const uint64_t vsw = atomic_load_explicit(&g_vsnprintf_wide_calls, memory_order_relaxed);
    const uint64_t mwl = atomic_load_explicit(&g_mb_to_wide_len_calls, memory_order_relaxed);
    const uint64_t dm = atomic_load_explicit(&g_draw_model_calls, memory_order_relaxed);
    const uint64_t ma = atomic_load_explicit(&g_mat_apply_calls, memory_order_relaxed);
    const uint64_t dmesh = atomic_load_explicit(&g_draw_mesh_calls, memory_order_relaxed);
    const uint64_t sdt = atomic_load_explicit(&g_set_domain_tex_calls, memory_order_relaxed);
    const uint64_t mto = atomic_load_explicit(&g_mat_tex_override_calls, memory_order_relaxed);
    const uint64_t mtb = atomic_load_explicit(&g_mat_tex_bind_calls, memory_order_relaxed);
    const uint64_t snc = atomic_load_explicit(&g_scene_node_collect_calls, memory_order_relaxed);
    printf("Engine native: uploadConstants=%llu, yebisWrap=%llu, yebisFactor=%llu, "
           "frustumTestPlane=%llu, matApplyTextures=%llu, updateConstBuf=%llu, "
           "occMarkChildrenInvis=%llu, occUpdateQueryState=%llu, gparamBlendWorker=%llu, "
           "allocBucket=%llu, frustumTestAABB=%llu, gparamTableLookup=%llu, "
           "cullVolumeTestSphere=%llu, cullVolumeTestBox=%llu, paramLookupU32=%llu, "
           "paramLookupPtr3=%llu, resNameEq=%llu, resRepoFind=%llu, eventFlag=%llu, "
           "hashset13=%llu, setTex=%llu/%llu, setCB=%llu/%llu/%llu, aabbObb=%llu, "
           "dlHeap=%llu/%llu/%llu, sort16=%llu, mutexInit=%llu, ret0=%llu, nop=%llu, "
           "commitVB=%llu, lightMutex=%llu/%llu, matHasX=%llu, matEnd=%llu, heapOfPtr=%llu, "
           "resMapFind=%llu, bindStage=%llu, zeroClear=%llu, applyClear=%llu, "
           "listFlag=%llu, vec88Find=%llu, vsnprintfW=%llu, mbWideLen=%llu, "
           "drawModel=%llu, matApply=%llu, drawMesh=%llu, matTex=%llu/%llu, sceneCollect=%llu\n",
           (unsigned long long)uc, (unsigned long long)yw, (unsigned long long)yf,
           (unsigned long long)ft, (unsigned long long)mt, (unsigned long long)cb,
           (unsigned long long)omi, (unsigned long long)oup, (unsigned long long)gbw,
           (unsigned long long)ab, (unsigned long long)fa, (unsigned long long)gl,
           (unsigned long long)cs, (unsigned long long)cbv, (unsigned long long)plu,
           (unsigned long long)plp, (unsigned long long)rne, (unsigned long long)rrf,
           (unsigned long long)efg, (unsigned long long)hs13, (unsigned long long)spt,
           (unsigned long long)sdt,
           (unsigned long long)spc, (unsigned long long)sdc, (unsigned long long)svc,
           (unsigned long long)ao, (unsigned long long)dha, (unsigned long long)dhf,
           (unsigned long long)dhaa, (unsigned long long)s16, (unsigned long long)mi,
           (unsigned long long)r0, (unsigned long long)np, (unsigned long long)cvb,
           (unsigned long long)lml, (unsigned long long)lmu, (unsigned long long)mhx,
           (unsigned long long)men, (unsigned long long)hop, (unsigned long long)rmf,
           (unsigned long long)bgs, (unsigned long long)zcl, (unsigned long long)acc,
           (unsigned long long)lfq, (unsigned long long)v88, (unsigned long long)vsw,
           (unsigned long long)mwl, (unsigned long long)dm, (unsigned long long)ma,
           (unsigned long long)dmesh, (unsigned long long)mto, (unsigned long long)mtb,
           (unsigned long long)snc);
}

#ifdef BB_ENGINE_NATIVE_TEST_EXPORTS
void runtime_engine_native_set_test_base(uint64_t image_base, int has_yebis_factor) {
    g_engine_image_base = image_base;
    g_has_yebis_factor = has_yebis_factor;
}

void runtime_engine_native_set_test_upload_const(int has_upload_const) {
    g_has_upload_const = has_upload_const;
}

void runtime_engine_native_set_test_upload_fast(int direct_memcpy, int has_alloc_bucket) {
    g_direct_upload_memcpy = direct_memcpy;
    g_has_alloc_bucket = has_alloc_bucket;
}

void runtime_engine_native_set_test_gparam_lerp_mask(uint32_t mask) {
    g_gparam_lerp_mask = mask;
}

void runtime_engine_native_set_test_sync_flags(int has_mutex_is_init, int has_ret0, int has_nop,
                                               int has_heap_mgr_fast, int has_fmt_bytes) {
    g_has_mutex_is_init = has_mutex_is_init;
    g_has_ret0_leaf = has_ret0;
    g_has_nop_leaf = has_nop;
    g_has_heap_mgr_fast = has_heap_mgr_fast;
    g_has_fmt_bytes = has_fmt_bytes;
}

void runtime_engine_native_set_test_render_flags(int has_set_pixel_cb, int has_mat_has_x,
                                                 int has_draw_mesh, int leaf_mask) {
    g_has_set_pixel_cb = has_set_pixel_cb;
    g_has_mat_has_x = has_mat_has_x;
    g_has_draw_mesh = has_draw_mesh;
    g_has_mat_leaf_21c5860 = (leaf_mask >> 0) & 1;
    g_has_mat_leaf_e4b0a0 = (leaf_mask >> 1) & 1;
    g_has_mat_leaf_21c4250 = (leaf_mask >> 2) & 1;
    g_has_mat_leaf_229cab0 = (leaf_mask >> 3) & 1;
    g_has_mat_leaf_edf990 = (leaf_mask >> 4) & 1;
}

void runtime_engine_native_set_test_mat_tex_flags(int has_set_pixel_tex, int has_set_domain_tex,
                                                  int has_set_domain_cb, int has_update_cb,
                                                  int has_wrap_a, int has_wrap_b) {
    g_has_set_pixel_tex = has_set_pixel_tex;
    g_has_set_domain_tex = has_set_domain_tex;
    g_has_set_domain_cb = has_set_domain_cb;
    g_has_update_cb = has_update_cb;
    g_has_wrap_getter_a = has_wrap_a;
    g_has_wrap_getter_b = has_wrap_b;
}

void runtime_engine_native_get_test_hooks(const void **out_native, BbNativeRc *out_rc,
                                          uint64_t *out_offsets, size_t *out_sizes,
                                          int max_count, int *out_count) {
    struct Entry {
        uint64_t offset;
        size_t size;
        const void *native_fn;
        BbNativeRc rc_fn;
    };
    struct Entry entries[46 + ENG_EXTRA_COUNT] = {
        {ENG_UPLOAD_CONST_OFFSET, ENG_UPLOAD_CONST_SIZE,
         (const void *)native_upload_constants, native_upload_constants_rc},
        {ENG_YEBIS_WRAP_OFFSET, ENG_YEBIS_WRAP_SIZE,
         (const void *)native_yebis_wrap, native_yebis_wrap_rc},
        {ENG_YEBIS_FACTOR_OFFSET, ENG_YEBIS_FACTOR_SIZE,
         (const void *)native_yebis_factor, native_yebis_factor_rc},
        {ENG_FRUSTUM_TEST_OFFSET, ENG_FRUSTUM_TEST_SIZE,
         (const void *)native_frustum_test_plane, native_frustum_test_plane_rc},
        {ENG_MAT_APPLY_TEX_OFFSET, ENG_MAT_APPLY_TEX_SIZE,
         (const void *)native_mat_apply_textures, native_mat_apply_textures_rc},
        {ENG_UPDATE_CB_OFFSET, ENG_UPDATE_CB_SIZE,
         (const void *)native_update_const_buf, native_update_const_buf_rc},
        {ENG_OCC_MARK_INVIS_OFFSET, ENG_OCC_MARK_INVIS_SIZE,
         (const void *)native_occ_mark_invis, native_occ_mark_invis_rc},
        {ENG_OCC_UPDATE_OFFSET, ENG_OCC_UPDATE_SIZE,
         (const void *)native_occ_update_query_state, native_occ_update_query_state_rc},
        {ENG_GPARAM_BLEND_OFFSET, ENG_GPARAM_BLEND_SIZE,
         (const void *)native_gparam_blend_worker, native_gparam_blend_worker_rc},
        {ENG_ALLOC_BUCKET_OFFSET, ENG_ALLOC_BUCKET_SIZE,
         (const void *)native_alloc_bucket, native_alloc_bucket_rc},
        {ENG_FRUSTUM_AABB_OFFSET, ENG_FRUSTUM_AABB_SIZE,
         (const void *)native_frustum_test_aabb, native_frustum_test_aabb_rc},
        {ENG_GPARAM_LOOKUP_OFFSET, ENG_GPARAM_LOOKUP_SIZE,
         (const void *)native_gparam_table_lookup, native_gparam_table_lookup_rc},
        {ENG_CULL_SPHERE_OFFSET, ENG_CULL_SPHERE_SIZE,
         (const void *)native_cull_volume_test_sphere, native_cull_volume_test_sphere_rc},
        {ENG_CULL_BOX_OFFSET, ENG_CULL_BOX_SIZE,
         (const void *)native_cull_volume_test_box, native_cull_volume_test_box_rc},
        {ENG_PARAM_LOOKUP_U32_OFFSET, ENG_PARAM_LOOKUP_U32_SIZE,
         (const void *)native_param_lookup_u32, native_param_lookup_u32_rc},
        {ENG_PARAM_LOOKUP_PTR3_OFFSET, ENG_PARAM_LOOKUP_PTR3_SIZE,
         (const void *)native_param_lookup_ptr3, native_param_lookup_ptr3_rc},
        {ENG_FD4_RESREPO_FIND_OFFSET, ENG_FD4_RESREPO_FIND_SIZE,
         (const void *)native_fd4_resrepo_find, native_fd4_resrepo_find_rc},
        {ENG_FD4_RESNAME_EQUALS_OFFSET, ENG_FD4_RESNAME_EQUALS_SIZE,
         (const void *)native_fd4_resname_equals, native_fd4_resname_equals_rc},
        {ENG_EVENT_FLAG_GET_OFFSET, ENG_EVENT_FLAG_GET_SIZE,
         (const void *)native_event_flag_get, native_event_flag_get_rc},
        {ENG_HASHSET13_SCAN_OFFSET, ENG_HASHSET13_SCAN_SIZE,
         (const void *)native_hashset13_scan, native_hashset13_scan_rc},
        {ENG_SET_PIXEL_TEX_OFFSET, ENG_SET_PIXEL_TEX_SIZE,
         (const void *)native_set_pixel_textures, native_set_pixel_textures_rc},
        {ENG_SET_PIXEL_CB_OFFSET, ENG_SET_PIXEL_CB_SIZE,
         (const void *)native_set_pixel_cb, native_set_pixel_cb_rc},
        {ENG_SET_DOMAIN_CB_OFFSET, ENG_SET_DOMAIN_CB_SIZE,
         (const void *)native_set_domain_cb, native_set_domain_cb_rc},
        {ENG_SET_VERTEX_CB_OFFSET, ENG_SET_VERTEX_CB_SIZE,
         (const void *)native_set_vertex_cb, native_set_vertex_cb_rc},
        {ENG_AABB_OBB_INTERSECT_OFFSET, ENG_AABB_OBB_INTERSECT_SIZE,
         (const void *)native_aabb_obb_intersect, native_aabb_obb_intersect_rc},
        {ENG_DLHEAP_ALLOC_OFFSET, ENG_DLHEAP_ALLOC_SIZE,
         (const void *)native_dlheap_alloc, native_dlheap_alloc_rc},
        {ENG_DLHEAP_FREE_OFFSET, ENG_DLHEAP_FREE_SIZE,
         (const void *)native_dlheap_free, native_dlheap_free_rc},
        {ENG_DLHEAP_ALLOC_ALIGNED_OFFSET, ENG_DLHEAP_ALLOC_ALIGNED_SIZE,
         (const void *)native_dlheap_alloc_aligned, native_dlheap_alloc_aligned_rc},
        {ENG_STD_SORT_PAIR16_OFFSET, ENG_STD_SORT_PAIR16_SIZE,
         (const void *)native_std_sort_pair16, native_std_sort_pair16_rc},
        {ENG_MUTEX_IS_INIT_OFFSET, ENG_MUTEX_IS_INIT_SIZE,
         (const void *)native_mutex_is_init, native_mutex_is_init_rc},
        {ENG_RET0_LEAF_OFFSET, ENG_RET0_LEAF_SIZE,
         (const void *)native_ret0_leaf, native_ret0_leaf_rc},
        {ENG_NOP_LEAF_OFFSET, ENG_NOP_LEAF_SIZE,
         (const void *)native_nop_leaf, native_nop_leaf_rc},
        {ENG_COMMIT_VB_OFFSET, ENG_COMMIT_VB_SIZE,
         (const void *)native_commit_vertex_buffers, native_commit_vertex_buffers_rc},
        {ENG_LIGHT_MUTEX_LOCK_OFFSET, ENG_LIGHT_MUTEX_LOCK_SIZE,
         (const void *)native_light_mutex_lock, native_light_mutex_lock_rc},
        {ENG_LIGHT_MUTEX_UNLOCK_OFFSET, ENG_LIGHT_MUTEX_UNLOCK_SIZE,
         (const void *)native_light_mutex_unlock, native_light_mutex_unlock_rc},
        {ENG_MAT_HAS_X_OFFSET, ENG_MAT_HAS_X_SIZE,
         (const void *)native_mat_has_x, native_mat_has_x_rc},
        {ENG_MAT_END_OFFSET, ENG_MAT_END_SIZE,
         (const void *)native_mat_end, native_mat_end_rc},
        {ENG_HEAP_OF_PTR_OFFSET, ENG_HEAP_OF_PTR_SIZE,
         (const void *)native_heap_of_pointer, native_heap_of_pointer_rc},
        {ENG_RES_MAP_FIND_OFFSET, ENG_RES_MAP_FIND_SIZE,
         (const void *)native_res_map_find, native_res_map_find_rc},
        {ENG_BIND_GFX_STAGE_OFFSET, ENG_BIND_GFX_STAGE_SIZE,
         (const void *)native_bind_gfx_stage, native_bind_gfx_stage_rc},
        {ENG_ZERO_CLEAR_OFFSET, ENG_ZERO_CLEAR_SIZE,
         (const void *)native_zero_clear, native_zero_clear_rc},
        {ENG_APPLY_CLEAR_COLORS_OFFSET, ENG_APPLY_CLEAR_COLORS_SIZE,
         (const void *)native_apply_clear_colors, native_apply_clear_colors_rc},
        {ENG_LIST_FLAG_QUERY_OFFSET, ENG_LIST_FLAG_QUERY_SIZE,
         (const void *)native_list_flag_query, native_list_flag_query_rc},
        {ENG_VEC88_FIND_OFFSET, ENG_VEC88_FIND_SIZE,
         (const void *)native_vec88_find, native_vec88_find_rc},
        {ENG_VSNPRINTF_WIDE_OFFSET, ENG_VSNPRINTF_WIDE_SIZE,
         (const void *)native_vsnprintf_wide, native_vsnprintf_wide_rc},
        {ENG_MB_TO_WIDE_LEN_OFFSET, ENG_MB_TO_WIDE_LEN_SIZE,
         (const void *)native_mb_to_wide_len, native_mb_to_wide_len_rc},
    };
    for (int i = 0; i < ENG_EXTRA_COUNT; ++i)
        entries[46 + i] = (struct Entry){engine_extra[i].offset, engine_extra[i].size,
                                        engine_extra[i].native_fn, engine_extra[i].rc_fn};
    const int count = 46 + ENG_EXTRA_COUNT;
    const int n = max_count < count ? max_count : count;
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
void runtime_engine_native_load(uint64_t image_base) { (void)image_base; }
void runtime_engine_native_report(void) {}
void runtime_engine_native_set_commit_vb_pre_hook(BbEngineCommitVbPreHook fn) { (void)fn; }
#endif
