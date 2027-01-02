#ifndef BB_RUNTIME_H
#define BB_RUNTIME_H
#include <time.h>
#include <stdint.h>
#include <stddef.h>
#ifndef _WIN32
#include "platform.h"
#include <setjmp.h>
/* Recovery point for speculative guest memory reads on this thread (probe.c fault handler). */
extern __thread sigjmp_buf *runtime_fault_recover;
/* Restarts the game (in-game settings menu, render resolution change). */
void runtime_restart(void);
#endif
#ifdef __x86_64__
#define ABI __attribute__((sysv_abi))
#else
/* arm64: guest code reaches host functions through bbcpu's call bridge (src/cpu/hostcall.S). */
#define ABI
#endif
typedef void (ABI *GuestCallback)(void);
/* Calls guest function fn with up to 6 integer/pointer arguments: through bbcpu when guest code
 * is translated (docs/ARM64_NATIVE.md), else directly. Host functions are called directly. */
uint64_t runtime_guest_call(const void *fn, int count, const uint64_t *args);
uint64_t runtime_guest_call_abi(const void *fn, int count, const uint64_t *args);
void runtime_guest_memcpy(void *dst, const void *src, size_t size);
void runtime_start(uint64_t capabilities);
uintptr_t runtime_resolve(const char *name, int is_data);
/* A host version of an import the loader would bind to a linked module's export at `native`
 * (image address): a few C library functions the host serves from what that code holds. 0: bind
 * the export. */
uintptr_t runtime_resolve_native(const char *name, int is_data, uintptr_t native);
void runtime_report(void);
void runtime_finalize(void *dso);
uintptr_t runtime_mutex_resolve(const char *name);
void runtime_mutex_report(void);
uintptr_t runtime_memory_resolve(const char *name);
void runtime_memory_report(void);
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
/* Direct memory past the game's size for the port's own guest allocations (runtime_memory.c). */
int runtime_extra_direct_map(uint64_t size, uint64_t alignment, void **out);
/* The CPU is about to write the range outside guest code (a file read): tells the GPU side. */
void runtime_memory_note_write(uintptr_t address, uint64_t size);
void runtime_memory_note_cpu_write(uintptr_t address, uint64_t size);
void runtime_memory_prepare_cpu_write(uintptr_t address, uint64_t size);
/* bbport (frame stats): a guest thread was blocked `ns` in the runtime (0 cond, 1 mutex, 2 sema, 3 sleep). */
void runtime_wait_note(int kind, uint64_t ns);
void runtime_wait_report(double frames);
void runtime_guest_call_sites(uint64_t out[3]);
/* bbport: times the game's heap asked for more memory (posix_mmap): a sign it leaks. */
uint64_t runtime_heap_growths(void);
int runtime_wait_timing_enabled(void);
static inline uint64_t runtime_wait_clock(void) {
#if defined(__APPLE__) && (!defined(_POSIX_C_SOURCE) || defined(_DARWIN_C_SOURCE))
    return clock_gettime_nsec_np(CLOCK_MONOTONIC);
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
#endif
}
const char *runtime_import_name(const char *name);
uintptr_t runtime_rwlock_resolve(const char *name);
void runtime_rwlock_report(void);
void runtime_set_libc_tls(const void *data, uint64_t filesz, uint64_t memsz);
void runtime_set_module_tls(uint64_t module, const void *data, uint64_t filesz, uint64_t memsz);
void runtime_set_procparam(void *param);
void **runtime_application_heap_api(void);
uintptr_t runtime_thread_resolve(const char *name);
void runtime_thread_report(void);
void runtime_set_main_tls(const void *data, uint64_t filesz, uint64_t memsz, uint64_t align);
void runtime_thread_attach_main(void);
const char *runtime_thread_name(void);
int32_t *runtime_errno(void);
uintptr_t runtime_sema_resolve(const char *name);
void runtime_sema_report(void);
unsigned runtime_sema_waiters(uint32_t id);
int32_t runtime_sema_wait_host(uint32_t id, int32_t need, uint32_t *timeout);
int32_t runtime_sema_signal_host(uint32_t id, int32_t count);
uintptr_t runtime_time_resolve(const char *name);
void runtime_content_configure(const uint32_t values[5]);
uintptr_t runtime_content_resolve(const char *name);
void runtime_content_report(void);
typedef struct { const char *name; void *function; } RuntimeExport;
#define RUNTIME_LOOKUP(table, nid) runtime_lookup(table, sizeof(table)/sizeof(*(table)), nid)
const char *runtime_symbol(const char *nid);
uintptr_t runtime_lookup(const RuntimeExport *table, size_t count, const char *nid);
uintptr_t runtime_kernel_resolve(const char *name);
uintptr_t runtime_file_resolve(const char *name);
uintptr_t runtime_services_resolve(const char *name);
/* Online play (runtime_net.c, BB_ONLINE=1): the online module answers the network and PSN imports. */
void runtime_trophy_configure(const char *title);
int32_t runtime_trophy_unlock(int32_t id, int32_t *platinum);
void runtime_net_configure(const char *app0, const char *serial, const char *title, const char *version);
int runtime_net_enabled(void);
int runtime_net_symbol(const char *symbol);
uintptr_t runtime_net_resolve(const char *name);
void runtime_net_image_mapped(uint8_t *image, uint64_t size);
void runtime_net_image_ready(uintptr_t base, uint64_t size);
void runtime_net_start(void);
/* Guest threads for host code (the online module's NP threads); 0 or a positive errno value. */
int32_t runtime_thread_spawn(void **thread, void *(ABI *entry)(void *), void *argument, uint64_t stack, const char *name);
int32_t runtime_thread_join_spawned(void *thread, void **result);
__attribute__((noreturn)) void runtime_thread_exit(void *value);
void runtime_file_report(void);
void runtime_file_configure(const char *app0, const char *user);
int runtime_file_mount(const char *guest, const char *host);
void runtime_file_unmount(const char *guest);
int runtime_file_translate(const char *guest, char *out, size_t size);
int64_t runtime_file_open(const char *path, int flags, int mode);
int64_t runtime_file_close(int fd);
int64_t runtime_file_read(int fd, void *buffer, uint64_t size);
int64_t runtime_file_pread(int fd, void *buffer, uint64_t size, int64_t offset);
int64_t runtime_file_write(int fd, const void *buffer, uint64_t size);
int64_t runtime_file_lseek(int fd, int64_t offset, int whence);
int64_t runtime_file_stat(const char *path, void *guest_stat);
int64_t runtime_file_fstat(int fd, void *guest_stat);
int64_t runtime_file_getdents(int fd, char *buffer, uint64_t size, int64_t *base);
void runtime_thread_keys_cleanup(void);
/* Guest-visible errno values are FreeBSD's. */
int32_t runtime_guest_errno(int host_errno);
void *runtime_low_map(size_t size, int prot);
/* BB_NATIVE_LIB: native versions of game functions replace the game's (runtime_native.c). */
void runtime_native_load(uint64_t image_base);
/* iOS: the game's spinning mutex as host code (runtime_game_lock.c). */
void runtime_game_lock_load(uint64_t image_base);
/* Native DL::Crc64::update (runtime_crc64.c). */
void runtime_crc64_load(uint64_t image_base);
/* Native FD4::JobSystem::runAndWait with staged wait backoff (runtime_job_wait.c). */
void runtime_job_wait_load(uint64_t image_base);
/* Native block memcpy helpers with write-trap lifting and notices (runtime_memcpy.c). */
void runtime_memcpy_blocks_load(uint64_t image_base);
/* Native GNM helpers (runtime_gnm_native.c): prefetchIntoL2 no-op and opt-in drawIndex* emitters. */
typedef void (*RuntimeGnmDrawHook)(void *cmdbuf, uint64_t ret_addr);
void runtime_gnm_native_load(uint64_t image_base);
/* Opt-in native FMOD SFXReverb core (runtime_fmod_native.c, BB_NATIVE_FMOD=1). */
void runtime_fmod_native_load(uint64_t image_base);
/* Opt-in native Havok Cloth & Math leaf kernels (runtime_havok_native.c, BB_NATIVE_HAVOK=1). */
void runtime_havok_native_load(uint64_t image_base);
/* Opt-in native Havok solver & cloth capsule kernels (runtime_havok_solver_native.c, BB_NATIVE_HAVOK=1). */
void runtime_havok_solver_native_load(uint64_t image_base);
void runtime_havok_solver_native_report(void);
/* Opt-in native Havok contact constraint solver (runtime_havok_contact_native.c, BB_NATIVE_HAVOK=1). */
void runtime_havok_contact_native_load(uint64_t image_base);
void runtime_havok_contact_native_report(void);
/* Opt-in native Havok generic constraint solver (runtime_havok_generic_native.c, BB_NATIVE_HAVOK=1). */
void runtime_havok_generic_native_load(uint64_t image_base);
void runtime_havok_generic_native_report(void);
/* Opt-in native FD4::Skeleton bone-matrix kernels (runtime_skel_native.c, BB_NATIVE_SKEL=1). */
void runtime_skel_native_load(uint64_t image_base);
/* Native zlib pure-leaf kernels (runtime_zlib_native.c, default enabled, BB_NATIVE_ZLIB=0 opts out). */
void runtime_zlib_native_load(uint64_t image_base);
void runtime_zlib_native_report(void);
/* Native engine hot functions (runtime_engine_native.c, default enabled, BB_NATIVE_ENGINE=0 opts out). */
typedef void (*BbEngineCommitVbPreHook)(uint64_t binder, uint64_t context, uint64_t state,
                                        uint32_t stage_idx, uint32_t hw_stage);
void runtime_engine_native_load(uint64_t image_base);
void runtime_engine_native_report(void);
void runtime_engine_native_set_commit_vb_pre_hook(BbEngineCommitVbPreHook fn);
/* Native HKS 5.1 vm_execute (runtime_lua_native.c, default enabled, BB_LUA_NATIVE=0 opts out). */
void runtime_lua_native_load(uint64_t image_base);
void runtime_lua_native_report(void);
#ifdef __APPLE__
void runtime_flush_pgo_profiles(void);
#endif
void runtime_gnm_native_set_draw_hook(RuntimeGnmDrawHook hook);
int runtime_gnm_native_has_draw(uint64_t offset);
/* The game's command buffers: one writer at a time, BB_CB_PROBE=1 reports (runtime_cmdbuf.c). */
void runtime_cmdbuf_load(uint64_t image_base);
void runtime_cmdbuf_fault_report(void);
uintptr_t runtime_ajm_resolve(const char *name);
void runtime_ajm_report(void);
uintptr_t runtime_audio_resolve(const char *name);
void runtime_audio_report(void);
void runtime_audio_set_background(int muted);
uintptr_t runtime_pad_resolve(const char *name);
void runtime_pad_report(void);
uintptr_t runtime_rtc_resolve(const char *name);
uintptr_t runtime_libc_resolve(const char *name); /* runtime_libc.c: iOS only */
const char *runtime_file_user_dir(void);
void runtime_savedata_configure(const char *title);
uintptr_t runtime_savedata_resolve(const char *name);
void runtime_savedata_report(void);
void runtime_thread_attach_host(const char *name);
#include "runtime_heap.h"

#endif
