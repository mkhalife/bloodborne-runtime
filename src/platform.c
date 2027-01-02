/* Host platform layer (platform.h): Linux and macOS implementations. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define BB_PLATFORM_IMPL
#include "platform.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/resource.h>

#define LOW_PAGE UINT64_C(16384)
static uint64_t low_align(uint64_t n) { return (n+LOW_PAGE-1) & ~(LOW_PAGE-1); }
static pthread_mutex_t low_lock=PTHREAD_MUTEX_INITIALIZER;
uint64_t bb_image_base;
static uintptr_t low_next=BB_LOW_MIN;

#ifndef __APPLE__
#include <dirent.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <asm/prctl.h>

uint64_t bb_gettid(void) { return (uint64_t)syscall(SYS_gettid); }
int bb_list_threads(BbThreadTime *out, int max) { (void)out; (void)max; return 0; }
void bb_dump_threads_state(void) {}
void bb_system_memory_events(uint64_t out[4]) { out[0]=out[1]=out[2]=out[3]=0; }
size_t bb_read_memory(void *dst, uintptr_t src, size_t n) {
    struct iovec local={dst,n}, remote={(void *)src,n};
    const ssize_t got=process_vm_readv(getpid(),&local,1,&remote,1,0);
    return got>0 ? (size_t)got : 0;
}
int bb_describe_mapping(uintptr_t address, char *out, size_t size) {
    FILE *maps=fopen("/proc/self/maps","r");
    int found=0;
    while (maps && !found && fgets(out,(int)size,maps)) {
        unsigned long from, to;
        if (sscanf(out,"%lx-%lx",&from,&to)==2 && address>=from && address<to) found=1;
    }
    if (maps) fclose(maps);
    return found;
}
int bb_shared_memory(const char *name, uint64_t size) {
    int fd=memfd_create(name,MFD_CLOEXEC);
    if (fd>=0 && ftruncate(fd,(off_t)size)) { close(fd); return -1; }
    return fd;
}
void bb_shared_memory_zero(int fd, unsigned char *view, uint64_t offset, uint64_t size) {
    (void)view;
    fallocate(fd,FALLOC_FL_PUNCH_HOLE|FALLOC_FL_KEEP_SIZE,(off_t)offset,(off_t)size);
}
void *bb_map_shared_high(int fd, uint64_t size) { (void)fd; (void)size; return NULL; }
void *bb_low_map(size_t size, int prot) {
    size=low_align(size);
    pthread_mutex_lock(&low_lock);
    void *p=MAP_FAILED;
    while (low_next+size<=BB_LOW_MAX) {
        p=mmap((void *)low_next,size,prot,MAP_PRIVATE|MAP_ANONYMOUS|MAP_FIXED_NOREPLACE,-1,0);
        low_next+=size+LOW_PAGE; /* unmapped gap catches overruns */
        if (p!=MAP_FAILED) break;
    }
    pthread_mutex_unlock(&low_lock);
    return p==MAP_FAILED ? NULL : p;
}
int bb_unmap_guest(uintptr_t at, size_t size) { return munmap((void *)at,size); }
int bb_mutex_timedlock(pthread_mutex_t *mutex, const struct timespec *deadline) { return pthread_mutex_timedlock(mutex,deadline); }
int bb_rwlock_timedrdlock(pthread_rwlock_t *lock, const struct timespec *deadline) { return pthread_rwlock_timedrdlock(lock,deadline); }
int bb_rwlock_timedwrlock(pthread_rwlock_t *lock, const struct timespec *deadline) { return pthread_rwlock_timedwrlock(lock,deadline); }
int bb_cond_init_monotonic(pthread_cond_t *cond) {
    pthread_condattr_t attr;
    int e=pthread_condattr_init(&attr);
    if (!e) e=pthread_condattr_setclock(&attr,CLOCK_MONOTONIC);
    if (!e) e=pthread_cond_init(cond,&attr);
    pthread_condattr_destroy(&attr);
    return e;
}
int bb_cond_timedwait_monotonic(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *deadline) {
    return pthread_cond_timedwait(cond,mutex,deadline);
}
void bb_sleep_until(uint64_t deadline_ns) {
    struct timespec t={(time_t)(deadline_ns/1000000000u),(long)(deadline_ns%1000000000u)};
    while (clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&t,NULL)) {}
}
void bb_set_thread_name(const char *name) { pthread_setname_np(pthread_self(),name); }
void bb_game_thread_priority(void) {}
int bb_random(void *buffer, size_t size) { return getrandom(buffer,size,0)<0 ? -1 : 0; }
void bb_latency_critical(void) {}
void bb_thread_qos(pthread_attr_t *attributes) { (void)attributes; }
unsigned bb_thread_qos_self(void) { return 0; }
void bb_guest_thread_qos_attr(pthread_attr_t *attributes, const char *name) { (void)attributes; (void)name; }
void bb_guest_thread_qos_self(const char *name) { (void)name; }
int bb_rt_register_current(const char *name) { (void)name; return -1; }
void bb_rt_unregister(int slot) { (void)slot; }
void bb_rt_frame_tick(int slot, uint64_t period_ns) { (void)slot; (void)period_ns; }
void bb_rt_heartbeat_current(void) {}
void bb_app_set_backgrounded(int bg) { (void)bg; }
int bb_app_is_backgrounded(void) { return 0; }
void bb_app_wait_foreground(void) {}
void bb_app_wake_foreground(void) {}
uintptr_t bb_thread_stack_top(void) {
    pthread_attr_t attr; void *base=NULL; size_t size=0;
    if (!pthread_getattr_np(pthread_self(),&attr)) { pthread_attr_getstack(&attr,&base,&size); pthread_attr_destroy(&attr); }
    return (uintptr_t)base+size;
}
void bb_thread_cpu_time(struct timeval *user, struct timeval *system) {
    struct rusage r;
    getrusage(RUSAGE_THREAD,&r);
    *user=r.ru_utime; *system=r.ru_stime;
}
void bb_close_from(int first) { syscall(SYS_close_range,(unsigned)first,~0u,0u); }
uint64_t bb_find_thread(const char *name) {
    pid_t tid=0;
    DIR *dir=opendir("/proc/self/task");
    struct dirent *e;
    while (!tid && dir && (e=readdir(dir))) {
        char path[300], comm[32]={0};
        snprintf(path,sizeof(path),"/proc/self/task/%s/comm",e->d_name);
        FILE *f=fopen(path,"r");
        if (!f) continue;
        if (fgets(comm,sizeof(comm),f) && !strncmp(comm,name,strlen(name))) tid=(pid_t)atoi(e->d_name);
        fclose(f);
    }
    if (dir) closedir(dir);
    return (uint64_t)tid;
}
int bb_signal_thread(uint64_t thread, int sig) { return (int)syscall(SYS_tgkill,getpid(),(pid_t)thread,sig); }
/* Async-signal-safe (the watchdog calls it from its signal handler). */
void bb_signal_other_threads(int sig, unsigned pause_us) {
    int dir=open("/proc/self/task",O_RDONLY|O_DIRECTORY);
    char buffer[4096];
    long n;
    pid_t self=(pid_t)syscall(SYS_gettid);
    while (dir>=0 && (n=syscall(SYS_getdents64,dir,buffer,sizeof(buffer)))>0)
        for (long at=0; at<n;) {
            struct { uint64_t ino; int64_t off; unsigned short reclen; unsigned char type; char name[]; } *d=(void *)(buffer+at);
            pid_t tid=(pid_t)strtol(d->name,NULL,10);
            if (tid>0 && tid!=self) { syscall(SYS_tgkill,getpid(),tid,sig); usleep(pause_us); }
            at+=d->reclen;
        }
    if (dir>=0) close(dir);
}
/* glibc owns FS; GS base is the guest TCB, read with gs:[0] (tcb_self). */
void bb_guest_tls_set(void *tcb) {
    if (syscall(SYS_arch_prctl,ARCH_SET_GS,(unsigned long)tcb)) { perror("STOP: arch_prctl(ARCH_SET_GS)"); exit(21); }
}
uint32_t bb_guest_tls_displacement(void) { return 0; }

#else /* macOS */
#include <os/lock.h>
#include <dlfcn.h>
#include <pthread/qos.h>
#include <objc/objc.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <stdatomic.h>
#include <TargetConditionals.h>
#include "bb_rt_policy.h"
#if TARGET_OS_IPHONE
/* iOS (proof of concept) has no <mach/mach_vm.h>; its vm_* calls take 64-bit addresses on arm64. */
#define mach_vm_address_t vm_address_t
#define mach_vm_size_t vm_size_t
#define mach_vm_read_overwrite vm_read_overwrite
#define mach_vm_region vm_region_64
#define mach_vm_allocate vm_allocate
#else
#include <mach/mach_vm.h>
#endif

uint64_t bb_gettid(void) { uint64_t id=0; pthread_threadid_np(NULL,&id); return id; }
int bb_list_threads(BbThreadTime *out, int max) {
    thread_act_array_t threads; mach_msg_type_number_t count=0;
    if (task_threads(mach_task_self(),&threads,&count)!=KERN_SUCCESS) return 0;
    int n=0;
    for (mach_msg_type_number_t i=0;i<count;++i) {
        thread_extended_info_data_t ext; mach_msg_type_number_t ext_count=THREAD_EXTENDED_INFO_COUNT;
        thread_identifier_info_data_t ident; mach_msg_type_number_t ident_count=THREAD_IDENTIFIER_INFO_COUNT;
        if (n<max && thread_info(threads[i],THREAD_EXTENDED_INFO,(thread_info_t)&ext,&ext_count)==KERN_SUCCESS &&
            thread_info(threads[i],THREAD_IDENTIFIER_INFO,(thread_info_t)&ident,&ident_count)==KERN_SUCCESS) {
            out[n].id=ident.thread_id;
            out[n].cpu_ns=ext.pth_user_time+ext.pth_system_time;
            snprintf(out[n].name,sizeof(out[n].name),"%s",ext.pth_name);
            /* Use ext.pth_name only: reading another thread's unretained dispatch_qaddr
             * and calling dispatch_queue_get_label races with queue teardown. */
            ++n;
        }
        mach_port_deallocate(mach_task_self(),threads[i]);
    }
    vm_deallocate(mach_task_self(),(vm_address_t)threads,count*sizeof(thread_act_t));
    return n;
}
#if defined(__aarch64__)
static uintptr_t dump_strip_pac(uintptr_t addr) {
#if defined(__has_feature)
#if __has_feature(ptrauth_calls)
    return (uintptr_t)__builtin_ptrauth_strip((void *)addr, 0);
#endif
#endif
    return addr & UINT64_C(0x0000ffffffffffff);
}
static void dump_format_sym(uintptr_t addr, char *out, size_t size) {
    Dl_info di;
    if (addr && dladdr((const void *)addr, &di)) {
        if (di.dli_sname) {
            snprintf(out, size, "%s+%#llx", di.dli_sname,
                     (unsigned long long)(addr - (uintptr_t)di.dli_saddr));
            return;
        }
        if (di.dli_fname) {
            const char *slash = strrchr(di.dli_fname, '/');
            snprintf(out, size, "%s+%#llx", slash ? slash + 1 : di.dli_fname,
                     (unsigned long long)(addr - (uintptr_t)di.dli_fbase));
            return;
        }
    }
    snprintf(out, size, "?");
}
#endif
void bb_dump_threads_state(void) {
    thread_act_array_t threads = NULL;
    mach_msg_type_number_t count = 0;
    if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) return;
    const mach_port_t self = mach_thread_self();
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
        if (threads[i] != self) {
            thread_extended_info_data_t ext;
            mach_msg_type_number_t ext_count = THREAD_EXTENDED_INFO_COUNT;
            thread_identifier_info_data_t ident;
            mach_msg_type_number_t ident_count = THREAD_IDENTIFIER_INFO_COUNT;
            const int has_ext = thread_info(threads[i], THREAD_EXTENDED_INFO,
                                            (thread_info_t)&ext, &ext_count) == KERN_SUCCESS;
            const int has_id = thread_info(threads[i], THREAD_IDENTIFIER_INFO,
                                           (thread_info_t)&ident, &ident_count) == KERN_SUCCESS;
            const unsigned long long tid = has_id ? (unsigned long long)ident.thread_id : 0ULL;
            const char *name = has_ext ? ext.pth_name : "";
            const int state = has_ext ? (int)ext.pth_run_state : -1;
            const int cpu = has_ext ? (int)ext.pth_cpu_usage : -1;
            const double cpu_s = has_ext ? (double)(ext.pth_user_time + ext.pth_system_time) / 1e9 : 0.0;
#if defined(__aarch64__)
            arm_thread_state64_t ts;
            mach_msg_type_number_t ts_count = ARM_THREAD_STATE64_COUNT;
            if (thread_get_state(threads[i], ARM_THREAD_STATE64,
                                 (thread_state_t)&ts, &ts_count) == KERN_SUCCESS) {
                const uintptr_t pc = dump_strip_pac((uintptr_t)arm_thread_state64_get_pc(ts));
                const uintptr_t lr = dump_strip_pac((uintptr_t)arm_thread_state64_get_lr(ts));
                uintptr_t fp = (uintptr_t)arm_thread_state64_get_fp(ts);
                char pc_sym[160], lr_sym[160];
                dump_format_sym(pc, pc_sym, sizeof(pc_sym));
                dump_format_sym(lr, lr_sym, sizeof(lr_sym));
                char bt[1152];
                size_t used = 0;
                bt[0] = '\0';
                for (int depth = 0; depth < 6 && fp != 0 && (fp & 7u) == 0; ++depth) {
                    uintptr_t frame[2] = {0, 0};
                    if (bb_read_memory(frame, fp, sizeof(frame)) != sizeof(frame)) break;
                    const uintptr_t caller = dump_strip_pac(frame[1]);
                    if (!caller) break;
                    char fsym[160];
                    dump_format_sym(caller, fsym, sizeof(fsym));
                    const int wrote = snprintf(bt + used, sizeof(bt) - used, "%s%#llx(%s)",
                                               depth ? " <- " : "", (unsigned long long)caller, fsym);
                    if (wrote <= 0 || (size_t)wrote >= sizeof(bt) - used) break;
                    used += (size_t)wrote;
                    if (frame[0] <= fp) break;
                    fp = frame[0];
                }
                fprintf(stdout, "  thread tid=%llu name='%s' state=%d cpu=%d time=%.2fs pc=%#llx(%s) lr=%#llx(%s) bt=[%s]\n",
                        tid, name, state, cpu, cpu_s,
                        (unsigned long long)pc, pc_sym, (unsigned long long)lr, lr_sym, bt);
            } else {
                fprintf(stdout, "  thread tid=%llu name='%s' state=%d cpu=%d time=%.2fs (no arm64 state)\n",
                        tid, name, state, cpu, cpu_s);
            }
#else
            fprintf(stdout, "  thread tid=%llu name='%s' state=%d cpu=%d time=%.2fs\n",
                    tid, name, state, cpu, cpu_s);
#endif
        }
        mach_port_deallocate(mach_task_self(), threads[i]);
    }
    mach_port_deallocate(mach_task_self(), self);
    vm_deallocate(mach_task_self(), (vm_address_t)threads, count * sizeof(thread_act_t));
    fflush(stdout);
}
void bb_system_memory_events(uint64_t out[4]) {
    vm_statistics64_data_t vm; mach_msg_type_number_t count=HOST_VM_INFO64_COUNT;
    out[0]=out[1]=out[2]=out[3]=0;
    static mach_port_t host;
    if (!host) host=mach_host_self();
    if (host_statistics64(host,HOST_VM_INFO64,(host_info64_t)&vm,&count)!=KERN_SUCCESS) return;
    out[0]=vm.compressions; out[1]=vm.decompressions; out[2]=vm.swapins; out[3]=vm.swapouts;
}
size_t bb_read_memory(void *dst, uintptr_t src, size_t n) {
    /* Page by page: a read stops at the first unreadable page, as process_vm_readv does. */
    size_t done=0;
    while (done<n) {
        const size_t room=4096-((src+done)&4095), chunk=n-done<room ? n-done : room;
        mach_vm_size_t got=0;
        if (mach_vm_read_overwrite(mach_task_self(),(mach_vm_address_t)(src+done),chunk,
                                   (mach_vm_address_t)((unsigned char *)dst+done),&got)!=KERN_SUCCESS || !got) break;
        done+=(size_t)got;
    }
    return done;
}
int bb_describe_mapping(uintptr_t address, char *out, size_t size) {
    mach_vm_address_t start=address;
    mach_vm_size_t length=0;
    vm_region_basic_info_data_64_t info;
    mach_msg_type_number_t count=VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object=MACH_PORT_NULL;
    if (mach_vm_region(mach_task_self(),&start,&length,VM_REGION_BASIC_INFO_64,(vm_region_info_t)&info,&count,&object)!=KERN_SUCCESS ||
        start>address) return 0;
    snprintf(out,size,"%llx-%llx %c%c%c%s\n",(unsigned long long)start,(unsigned long long)(start+length),
             info.protection&VM_PROT_READ ? 'r' : '-',info.protection&VM_PROT_WRITE ? 'w' : '-',
             info.protection&VM_PROT_EXECUTE ? 'x' : '-',info.shared ? " shared" : "");
    return 1;
}
int bb_shared_memory(const char *name, uint64_t size) {
    char path[64];
    for (unsigned attempt=0; attempt<16; ++attempt) {
        snprintf(path,sizeof(path),"/%.20s-%d-%u",name,(int)getpid(),attempt);
        int fd=shm_open(path,O_RDWR|O_CREAT|O_EXCL,0600);
#if TARGET_OS_IPHONE
        /* iOS (proof of concept): the app sandbox refuses POSIX shared memory; an unlinked
         * temporary file is mapped the same way (its clean pages can even be dropped under
         * memory pressure). */
        if (fd<0 && errno!=EEXIST) {
            const char *tmp=getenv("TMPDIR");
            char file[1024];
            snprintf(file,sizeof(file),"%s/%.20s-%d-%u",tmp ? tmp : "/tmp",name,(int)getpid(),attempt);
            fd=open(file,O_RDWR|O_CREAT|O_EXCL,0600);
            if (fd<0) { if (errno==EEXIST) continue; return -1; }
            unlink(file);
            fcntl(fd,F_SETFD,FD_CLOEXEC);
            if (ftruncate(fd,(off_t)size)) { close(fd); return -1; }
            return fd;
        }
#endif
        if (fd<0) { if (errno==EEXIST) continue; return -1; }
        shm_unlink(path);
        fcntl(fd,F_SETFD,FD_CLOEXEC);
        if (ftruncate(fd,(off_t)size)) { close(fd); return -1; }
        return fd;
    }
    return -1;
}
/* No hole punching in shared memory objects: the pages are cleared through the host view. The
 * memory compressor keeps zero pages almost free. */
void bb_shared_memory_zero(int fd, unsigned char *view, uint64_t offset, uint64_t size) {
#if TARGET_OS_IPHONE
    /* iOS: punch holes BEFORE considering view memset, so a clean backing_base alias
     * never turns released/zeroed pages into dirty resident RAM. */
    struct fpunchhole hole={.fp_flags=0,.reserved=0,.fp_offset=(off_t)offset,.fp_length=(off_t)size};
    if (!fcntl(fd,F_PUNCHHOLE,&hole)) return;
    {
        static atomic_uint punch_fail_count = 0;
        const unsigned n = atomic_fetch_add_explicit(&punch_fail_count, 1, memory_order_relaxed);
        if (n < 4 || (n & 63u) == 0) {
            fprintf(stderr, "Runtime: F_PUNCHHOLE failed (errno=%d, off=%llu, len=%llu, #%u); falling back to zero fill\n",
                    errno, (unsigned long long)offset, (unsigned long long)size, n + 1);
        }
    }
    if (view) { memset(view+offset,0,size); return; }
    static const unsigned char zeros[65536];
    for (uint64_t done=0;done<size;) {
        const uint64_t n=size-done<sizeof(zeros) ? size-done : sizeof(zeros);
        if (pwrite(fd,zeros,n,(off_t)(offset+done))!=(ssize_t)n) break;
        done+=n;
    }
#else
    if (view) { memset(view+offset,0,size); return; }
    (void)fd;
#endif
}
void *bb_map_shared_high(int fd, uint64_t size) {
#if TARGET_OS_IPHONE
    for (uint64_t cand = UINT64_C(0x7200000000); cand <= UINT64_C(0x7c00000000); cand += UINT64_C(0x100000000)) {
        vm_address_t at = (vm_address_t)cand;
        if (vm_allocate(mach_task_self(), &at, (vm_size_t)size, VM_FLAGS_FIXED) != KERN_SUCCESS) {
            continue;
        }
        void *p = mmap((void *)at, (size_t)size, PROT_READ|PROT_WRITE, MAP_SHARED|MAP_FIXED, fd, 0);
        if (p != MAP_FAILED) {
            return p;
        }
        vm_deallocate(mach_task_self(), at, (vm_size_t)size);
    }
    return NULL;
#else
    (void)fd; (void)size;
    return NULL;
#endif
}
/* The guest ranges are reserved (PROT_NONE) before any library starts: macOS hands out
 * addresses from the bottom of the address space, so Metal, MoltenVK or the system allocator
 * would otherwise place their memory where the game later maps its own with MAP_FIXED. */
static int low_reserved, user_reserved;
static int reserve(uintptr_t start, uintptr_t end) {
#ifdef __aarch64__
    /* Native arm64 ignores mmap hints in this part of the address space: a fixed allocation,
     * which fails rather than overlap anything. */
    mach_vm_address_t at=start;
    if (mach_vm_allocate(mach_task_self(),&at,end-start,VM_FLAGS_FIXED)==KERN_SUCCESS) {
        mprotect((void *)start,end-start,PROT_NONE);
        return 1;
    }
    fprintf(stderr,"bbport: cannot reserve guest addresses %#lx-%#lx; mapped there:\n",(unsigned long)start,(unsigned long)end);
    for (mach_vm_address_t a=start; a<end;) {
        mach_vm_size_t size=0; vm_region_basic_info_data_64_t info; mach_msg_type_number_t count=VM_REGION_BASIC_INFO_COUNT_64; mach_port_t object;
        if (mach_vm_region(mach_task_self(),&a,&size,VM_REGION_BASIC_INFO_64,(vm_region_info_t)&info,&count,&object) || a>=end) break;
        fprintf(stderr,"  %#llx-%#llx\n",(unsigned long long)a,(unsigned long long)(a+size));
        a+=size;
    }
    return 0;
#endif
    void *p=mmap((void *)start,end-start,PROT_NONE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE,-1,0);
    if (p==(void *)start) return 1;
    if (p!=MAP_FAILED) munmap(p,end-start);
    fprintf(stderr,"bbport: cannot reserve guest addresses %#lx-%#lx (got %p)\n",(unsigned long)start,(unsigned long)end,p);
    return 0;
}
__attribute__((constructor(101))) static void reserve_guest_ranges(void) {
    low_reserved=reserve(BB_LOW_MIN,BB_LOW_MAX);
    user_reserved=reserve(BB_USER_MIN,BB_USER_MAX);
}
static int in_range(uintptr_t at, size_t size, uintptr_t start, uintptr_t end) {
    return at>=start && at<=end && size<=end-at;
}
void *bb_low_map(size_t size, int prot) {
    size=low_align(size);
    pthread_mutex_lock(&low_lock);
    void *p=NULL;
    if (low_reserved) {
        /* The whole range is this process's: the bump pointer alone keeps blocks apart. */
        if (low_next+size<=BB_LOW_MAX) {
            p=mmap((void *)low_next,size,prot,MAP_PRIVATE|MAP_ANON|MAP_FIXED,-1,0);
            if (p==MAP_FAILED) p=NULL;
            else low_next+=size+LOW_PAGE;
        }
    } else {
        while (!p && low_next+size<=BB_LOW_MAX) {
            void *q=mmap((void *)low_next,size,prot,MAP_PRIVATE|MAP_ANON,-1,0);
            if (q==(void *)low_next) p=q;
            else if (q!=MAP_FAILED) munmap(q,size);
            low_next+=size+LOW_PAGE;
        }
    }
    pthread_mutex_unlock(&low_lock);
    return p;
}
int bb_unmap_guest(uintptr_t at, size_t size) {
    if ((user_reserved && in_range(at,size,BB_USER_MIN,BB_USER_MAX)) || (low_reserved && in_range(at,size,BB_LOW_MIN,BB_LOW_MAX)))
        return mmap((void *)at,size,PROT_NONE,MAP_PRIVATE|MAP_ANON|MAP_NORESERVE|MAP_FIXED,-1,0)==MAP_FAILED ? -1 : 0;
    return munmap((void *)at,size);
}
/* macOS has no timed mutex or rwlock locks: try, then sleep with a growing pause (50 us .. 1 ms). */
static int realtime_passed(const struct timespec *deadline) {
    struct timespec now;
    clock_gettime(CLOCK_REALTIME,&now);
    return now.tv_sec>deadline->tv_sec || (now.tv_sec==deadline->tv_sec && now.tv_nsec>=deadline->tv_nsec);
}
static int timed_try(int (*attempt)(void *), void *lock, const struct timespec *deadline) {
    if (deadline->tv_nsec<0 || deadline->tv_nsec>=1000000000) return EINVAL;
    for (long pause=50000;;) {
        int e=attempt(lock);
        if (e!=EBUSY) return e;
        if (realtime_passed(deadline)) return ETIMEDOUT;
        struct timespec t={0,pause};
        nanosleep(&t,NULL);
        if (pause<1000000) pause*=2;
    }
}
static int try_mutex(void *m) { return pthread_mutex_trylock(m); }
static int try_read(void *l) { return pthread_rwlock_tryrdlock(l); }
static int try_write(void *l) { return pthread_rwlock_trywrlock(l); }
int bb_mutex_timedlock(pthread_mutex_t *mutex, const struct timespec *deadline) { return timed_try(try_mutex,mutex,deadline); }
int bb_rwlock_timedrdlock(pthread_rwlock_t *lock, const struct timespec *deadline) { return timed_try(try_read,lock,deadline); }
int bb_rwlock_timedwrlock(pthread_rwlock_t *lock, const struct timespec *deadline) { return timed_try(try_write,lock,deadline); }
/* macOS condition variables wait on CLOCK_REALTIME deadlines; a relative wait is used instead. */
int bb_cond_init_monotonic(pthread_cond_t *cond) { return pthread_cond_init(cond,NULL); }
int bb_cond_timedwait_monotonic(pthread_cond_t *cond, pthread_mutex_t *mutex, const struct timespec *deadline) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC,&now);
    int64_t left=(int64_t)(deadline->tv_sec-now.tv_sec)*1000000000+(deadline->tv_nsec-now.tv_nsec);
    if (left<=0) return ETIMEDOUT;
    struct timespec relative={(time_t)(left/1000000000),(long)(left%1000000000)};
    return pthread_cond_timedwait_relative_np(cond,mutex,&relative);
}
void bb_sleep_until(uint64_t deadline_ns) {
    for (;;) {
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC,&now);
        const uint64_t at=(uint64_t)now.tv_sec*1000000000u+(uint64_t)now.tv_nsec;
        if (at>=deadline_ns) return;
        const uint64_t left=deadline_ns-at;
        struct timespec t={(time_t)(left/1000000000u),(long)(left%1000000000u)};
        nanosleep(&t,NULL);
    }
}
void bb_set_thread_name(const char *name) { pthread_setname_np(name); }
void bb_game_thread_priority(void) { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0); }
int bb_random(void *buffer, size_t size) { arc4random_buf(buffer,size); return 0; }
/* [[NSProcessInfo processInfo] beginActivityWithOptions:reason:] through the Objective-C runtime:
 * NSActivityUserInitiated | NSActivityLatencyCritical turns off timer coalescing and App Nap,
 * which delay the game's short sleeps and the GPU threads' wakeups. The activity is kept for the
 * whole process. Resolved at run time: programs without Foundation (the tests) skip it. */
static qos_class_t parse_qos_env(const char *env_name, qos_class_t fallback) {
    const char *env=getenv(env_name);
    if (!env || !*env) return fallback;
    if (!strcmp(env,"interactive")) return QOS_CLASS_USER_INTERACTIVE;
    if (!strcmp(env,"initiated")) return QOS_CLASS_USER_INITIATED;
    if (!strcmp(env,"default")) return QOS_CLASS_DEFAULT;
    if (!strcmp(env,"utility")) return QOS_CLASS_UTILITY;
    if (!strcmp(env,"background")) return QOS_CLASS_BACKGROUND;
    return fallback;
}
static int selective_qos_enabled(void) {
    const char *env=getenv("BB_SELECTIVE_QOS");
    if (env && *env) return env[0] != '0';
#if TARGET_OS_IPHONE
    return 1;
#else
    return 0;
#endif
}
static qos_class_t guest_thread_qos_class(const char *name) {
    if (!selective_qos_enabled()) return QOS_CLASS_USER_INTERACTIVE;
    if (name && strncmp(name,"GXRender",8)==0) return QOS_CLASS_USER_INTERACTIVE;
    if (name && strncmp(name,"FMOD",4)==0) {
        return parse_qos_env("BB_FMOD_QOS",QOS_CLASS_USER_INTERACTIVE);
    }
    const qos_class_t worker_qos=parse_qos_env("BB_WORKER_QOS",QOS_CLASS_DEFAULT);
    const qos_class_t frame_worker_qos=parse_qos_env("BB_FRAME_WORKER_QOS",worker_qos);
    if (name && strncmp(name,"HavokWorker",11)==0) {
        return parse_qos_env("BB_HAVOK_QOS",frame_worker_qos);
    }
    if (name && (strncmp(name,"GXWorker",8)==0 || strncmp(name,"SpCloth",7)==0 ||
                 strncmp(name,"CSCloth",7)==0 || strncmp(name,"CSChrThread",11)==0)) {
        return frame_worker_qos;
    }
    if (name && (strncmp(name,"FD4JobWorker",12)==0 || strncmp(name,"EzWorkPool",10)==0 ||
                 strncmp(name,"CSChrBackInitialize",19)==0 ||
                 strncmp(name,"FrpgSaveLoadMan",15)==0 || strncmp(name,"Core.Res.",9)==0)) {
        return worker_qos;
    }
    return parse_qos_env("BB_BG_QOS",QOS_CLASS_UTILITY);
}
void bb_thread_qos(pthread_attr_t *attributes) {
    static int qos=-1;
    if (qos < 0) {
        const char *env=getenv("BB_THREAD_QOS");
        qos=!env ? 0 : !strcmp(env,"interactive") ? QOS_CLASS_USER_INTERACTIVE
                     : !strcmp(env,"initiated") ? QOS_CLASS_USER_INITIATED : 0;
    }
    if (qos) pthread_attr_set_qos_class_np(attributes,(qos_class_t)qos,0);
}
void bb_guest_thread_qos_attr(pthread_attr_t *attributes, const char *name) {
    if (selective_qos_enabled()) {
        pthread_attr_set_qos_class_np(attributes,guest_thread_qos_class(name),0);
    } else {
        bb_thread_qos(attributes);
    }
}
void bb_guest_thread_qos_self(const char *name) {
    pthread_set_qos_class_self_np(guest_thread_qos_class(name),0);
}
unsigned bb_thread_qos_self(void) { return (unsigned)qos_class_self(); }

static pthread_mutex_t app_background_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t app_background_cond = PTHREAD_COND_INITIALIZER;
static atomic_int app_backgrounded = 0;
static atomic_int app_shutting_down = 0;
void bb_app_set_backgrounded(int bg) {
    const int v = bg ? 1 : 0;
    pthread_mutex_lock(&app_background_mutex);
    const int prev = atomic_exchange_explicit(&app_backgrounded, v, memory_order_release);
    if (prev && !v) {
        pthread_cond_broadcast(&app_background_cond);
    }
    pthread_mutex_unlock(&app_background_mutex);
}
void bb_app_wake_foreground(void) {
    pthread_mutex_lock(&app_background_mutex);
    atomic_store_explicit(&app_shutting_down, 1, memory_order_release);
    pthread_cond_broadcast(&app_background_cond);
    pthread_mutex_unlock(&app_background_mutex);
}
int bb_app_is_backgrounded(void) {
    return atomic_load_explicit(&app_backgrounded, memory_order_acquire);
}
void bb_app_wait_foreground(void) {
    if (pthread_main_np()) {
        return;
    }
    if (!atomic_load_explicit(&app_backgrounded, memory_order_acquire) ||
        atomic_load_explicit(&app_shutting_down, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&app_background_mutex);
    while (atomic_load_explicit(&app_backgrounded, memory_order_acquire) &&
           !atomic_load_explicit(&app_shutting_down, memory_order_acquire)) {
        pthread_cond_wait(&app_background_cond, &app_background_mutex);
    }
    pthread_mutex_unlock(&app_background_mutex);
}

/* ---- Opt-in adaptive Mach THREAD_TIME_CONSTRAINT_POLICY (BB_RT_THREADS=1; default 0) ----
 * Each registered frame-critical thread samples its per-frame CPU time and declares
 * max(1.25*p90, 1.10*peak) clamped to [1 ms, 0.75*period]. Leaving >=25% of each P-core period
 * prevents bb:GameMain or bb:VkRecorder from starving shadPS4:GpuCommandProcessor on 2-P-core
 * iPhones. A utility watchdog restores THREAD_STANDARD_POLICY + THREAD_PRECEDENCE_POLICY(15) if
 * a declared thread stalls past max(8*period, 250 ms), preventing the kernel's fail-safe demotion
 * to priority 0. */
#define BB_RT_MAX_THREADS 8
typedef struct RtSlot {
    _Atomic int active;
    _Atomic int declared;
    _Atomic int needs_redeclare;
    _Atomic uint64_t last_seen_ns;
    _Atomic uint64_t period_ns;
    thread_act_t port;
    uint64_t tid;
    uint64_t last_cpu_ns;
    uint32_t decl_count;
    uint32_t fail_count;
    uint32_t rearm_count;
    int ever_set;
    int rearm_pending;
    uint64_t last_logged_period_ns;
    BbRtWindow win;
    char name[32];
} RtSlot;
static RtSlot rt_slots[BB_RT_MAX_THREADS];
static _Thread_local int rt_tls_slot=-1;
static pthread_mutex_t rt_lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t rt_wd_once=PTHREAD_ONCE_INIT;
static mach_timebase_info_data_t rt_tb;
static int rt_wd_ok;

static uint32_t rt_ns_to_ticks(uint64_t ns) {
    if (!rt_tb.numer || !rt_tb.denom) return 0;
    const __uint128_t ticks=((__uint128_t)ns * rt_tb.denom) / rt_tb.numer;
    return ticks > UINT32_MAX ? UINT32_MAX : (uint32_t)ticks;
}

static void rt_restore_standard(thread_act_t port) {
    thread_standard_policy_data_t st={0};
    thread_policy_set(port,THREAD_STANDARD_POLICY,(thread_policy_t)&st,THREAD_STANDARD_POLICY_COUNT);
    /* Returning to standard drops QoS (cannot be re-applied with EPERM from another thread);
     * importance 15 keeps priority near user-interactive instead of dropping to 31. */
    thread_precedence_policy_data_t pr={15};
    thread_policy_set(port,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&pr,THREAD_PRECEDENCE_POLICY_COUNT);
}

static int rt_restore_standard_if_same(const RtSlot *s) {
    thread_identifier_info_data_t ii;
    mach_msg_type_number_t ic=THREAD_IDENTIFIER_INFO_COUNT;
    if (thread_info(s->port,THREAD_IDENTIFIER_INFO,(thread_info_t)&ii,&ic)==KERN_SUCCESS &&
        ii.thread_id==s->tid) {
        rt_restore_standard(s->port);
        return 1;
    }
    return 0;
}

static void *rt_watchdog_main(void *unused) {
    (void)unused;
    pthread_setname_np("bb:RtWatchdog");
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY,0);
    const struct timespec nap={0,100000000}; /* 100 ms */
    for (;;) {
        nanosleep(&nap,NULL);
        const uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        pthread_mutex_lock(&rt_lock);
        for (int i=0;i<BB_RT_MAX_THREADS;++i) {
            RtSlot *s=&rt_slots[i];
            if (!atomic_load_explicit(&s->active,memory_order_relaxed)) continue;
            if (!atomic_load_explicit(&s->declared,memory_order_relaxed)) continue;
            const uint64_t seen=atomic_load_explicit(&s->last_seen_ns,memory_order_relaxed);
            const uint64_t period=atomic_load_explicit(&s->period_ns,memory_order_relaxed);
            if (!bb_rt_is_stalled(seen,now,period)) continue;
            if (rt_restore_standard_if_same(s)) {
                fprintf(stderr,"RT policy: %s stalled %.0f ms; restored standard policy\n",
                        s->name,(double)(now-seen)/1e6);
            }
            atomic_store_explicit(&s->declared,0,memory_order_relaxed);
            atomic_store_explicit(&s->needs_redeclare,1,memory_order_release);
        }
        pthread_mutex_unlock(&rt_lock);
    }
    return NULL;
}

static void rt_start_watchdog(void) {
    mach_timebase_info(&rt_tb);
    pthread_t th;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)!=0) return;
    pthread_attr_setdetachstate(&attr,PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&attr,256u*1024u);
    if (pthread_create(&th,&attr,rt_watchdog_main,NULL)==0) rt_wd_ok=1;
    pthread_attr_destroy(&attr);
}

static int rt_threads_enabled(void) {
    static _Atomic int cached=-1;
    int v=atomic_load_explicit(&cached,memory_order_relaxed);
    if (__builtin_expect(v<0,0)) {
        const char *env=getenv("BB_RT_THREADS");
        v=(env && env[0]=='1' && env[1]=='\0') ? 1 : 0;
        atomic_store_explicit(&cached,v,memory_order_relaxed);
    }
    return v;
}

int bb_rt_register_current(const char *name) {
    if (!rt_threads_enabled()) return -1;
    pthread_once(&rt_wd_once,rt_start_watchdog);
    if (!rt_wd_ok || !rt_tb.numer || !rt_tb.denom) return -1;
    uint64_t tid=0;
    pthread_threadid_np(NULL,&tid);
    const thread_act_t port=pthread_mach_thread_np(pthread_self());
    int chosen=-1;
    pthread_mutex_lock(&rt_lock);
    for (int i=0;i<BB_RT_MAX_THREADS;++i) {
        if (!atomic_load_explicit(&rt_slots[i].active,memory_order_relaxed)) {
            RtSlot *s=&rt_slots[i];
            memset(&s->win,0,sizeof(s->win));
            s->port=port;
            s->tid=tid;
            s->last_cpu_ns=0;
            s->decl_count=0;
            s->fail_count=0;
            s->rearm_count=0;
            s->ever_set=0;
            s->rearm_pending=0;
            s->last_logged_period_ns=0;
            snprintf(s->name,sizeof(s->name),"%s",name ? name : "rt");
            atomic_store_explicit(&s->declared,0,memory_order_relaxed);
            atomic_store_explicit(&s->needs_redeclare,0,memory_order_relaxed);
            atomic_store_explicit(&s->last_seen_ns,0,memory_order_relaxed);
            atomic_store_explicit(&s->period_ns,0,memory_order_relaxed);
            atomic_store_explicit(&s->active,1,memory_order_release);
            chosen=i;
            break;
        }
    }
    pthread_mutex_unlock(&rt_lock);
    if (chosen>=0) {
        rt_tls_slot=chosen;
        printf("RT policy: registered '%s' (slot %d)\n",rt_slots[chosen].name,chosen);
    }
    return chosen;
}

void bb_rt_heartbeat_current(void) {
    const int slot=rt_tls_slot;
    if (__builtin_expect(slot<0 || slot>=BB_RT_MAX_THREADS,1)) return;
    RtSlot *s=&rt_slots[slot];
    if (!atomic_load_explicit(&s->active,memory_order_acquire)) return;
    atomic_store_explicit(&s->last_seen_ns,clock_gettime_nsec_np(CLOCK_UPTIME_RAW),
                          memory_order_relaxed);
}

void bb_rt_unregister(int slot) {
    if (slot<0 || slot>=BB_RT_MAX_THREADS) return;
    if (rt_tls_slot==slot) rt_tls_slot=-1;
    pthread_mutex_lock(&rt_lock);
    RtSlot *s=&rt_slots[slot];
    if (atomic_load_explicit(&s->active,memory_order_relaxed)) {
        if (atomic_load_explicit(&s->declared,memory_order_relaxed)) {
            (void)rt_restore_standard_if_same(s);
        }
        atomic_store_explicit(&s->declared,0,memory_order_relaxed);
        atomic_store_explicit(&s->active,0,memory_order_release);
    }
    pthread_mutex_unlock(&rt_lock);
}

void bb_rt_frame_tick(int slot, uint64_t period_ns) {
    if (__builtin_expect(slot<0 || slot>=BB_RT_MAX_THREADS || period_ns==0,1)) return;
    RtSlot *s=&rt_slots[slot];
    if (!atomic_load_explicit(&s->active,memory_order_acquire)) return;
    const uint64_t now_wall=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    const uint64_t now_cpu=clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
    const uint64_t prev_seen=atomic_exchange_explicit(&s->last_seen_ns,now_wall,memory_order_relaxed);
    atomic_store_explicit(&s->period_ns,period_ns,memory_order_relaxed);
    const int redeclare=atomic_exchange_explicit(&s->needs_redeclare,0,memory_order_acq_rel);
    if (s->last_cpu_ns==0 || redeclare || bb_rt_is_stalled(prev_seen,now_wall,period_ns)) {
        /* Drop CPU time spanning a stall or first tick so one spike does not pin the window. */
        if (redeclare || bb_rt_is_stalled(prev_seen,now_wall,period_ns)) {
            if (s->ever_set) s->rearm_pending=1;
            bb_rt_window_reset_declaration(&s->win);
        }
        s->last_cpu_ns=now_cpu;
        return;
    }
    const uint64_t delta_cpu=now_cpu>=s->last_cpu_ns ? (now_cpu-s->last_cpu_ns) : 0;
    s->last_cpu_ns=now_cpu;
    if (s->fail_count>=8) return;
    const uint64_t comp_ns=bb_rt_window_update(&s->win,delta_cpu,period_ns);
    if (comp_ns==0) return;
    thread_time_constraint_policy_data_t p={
        .period=rt_ns_to_ticks(period_ns),
        .computation=rt_ns_to_ticks(comp_ns),
        .constraint=rt_ns_to_ticks(period_ns),
        .preemptible=1,
    };
    pthread_mutex_lock(&rt_lock);
    if (!atomic_load_explicit(&s->active,memory_order_relaxed)) {
        pthread_mutex_unlock(&rt_lock);
        return;
    }
    const kern_return_t kr=thread_policy_set(s->port,THREAD_TIME_CONSTRAINT_POLICY,
                                             (thread_policy_t)&p,
                                             THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    const int prev_declared=atomic_load_explicit(&s->declared,memory_order_relaxed);
    atomic_store_explicit(&s->declared,bb_rt_next_declared(prev_declared,kr==KERN_SUCCESS),
                          memory_order_relaxed);
    uint32_t fc=0;
    int rearm_log=0;
    if (kr==KERN_SUCCESS) {
        s->fail_count=0;
        s->ever_set=1;
        if (s->rearm_pending) {
            s->rearm_pending=0;
            if (++s->rearm_count<=8) rearm_log=1;
        }
    } else {
        fc=++s->fail_count;
        atomic_store_explicit(&s->needs_redeclare,1,memory_order_release);
    }
    const uint32_t dc=++s->decl_count;
    const int period_changed=(kr==KERN_SUCCESS && s->last_logged_period_ns!=0 &&
                              s->last_logged_period_ns!=period_ns);
    if (kr==KERN_SUCCESS && (rearm_log || dc<=4 || (period_changed && dc<=16))) {
        s->last_logged_period_ns=period_ns;
    }
    pthread_mutex_unlock(&rt_lock);
    if (rearm_log) {
        printf("RT policy: %s re-armed period %.2f ms, comp %.2f ms (set)\n",
               s->name,(double)period_ns/1e6,(double)comp_ns/1e6);
    } else if ((kr==KERN_SUCCESS && (dc<=4 || (period_changed && dc<=16))) || (kr!=KERN_SUCCESS && fc<=4)) {
        printf("RT policy: %s period %.2f ms, comp %.2f ms (%s)\n",
               s->name,(double)period_ns/1e6,(double)comp_ns/1e6,
               kr==KERN_SUCCESS ? "set" : "failed");
    }
}
void bb_latency_critical(void) {
    const char *lc=getenv("BB_LATENCY_CRITICAL");
    if (lc && lc[0]=='0') return;
    typedef void *(*GetClass)(const char *);
    typedef SEL (*RegisterName)(const char *);
    typedef void *(*Send0)(void *, SEL);
    typedef void *(*SendString)(void *, SEL, const char *);
    typedef void *(*SendActivity)(void *, SEL, unsigned long long, void *);
    GetClass get_class=(GetClass)dlsym(RTLD_DEFAULT,"objc_getClass");
    RegisterName sel=(RegisterName)dlsym(RTLD_DEFAULT,"sel_registerName");
    void *send=dlsym(RTLD_DEFAULT,"objc_msgSend");
    if (!get_class || !sel || !send) return;
    void *process_class=get_class("NSProcessInfo"), *string_class=get_class("NSString");
    if (!process_class || !string_class) return;
    void *info=((Send0)send)(process_class,sel("processInfo"));
    void *reason=((SendString)send)(string_class,sel("stringWithUTF8String:"),"Bloodborne");
    const unsigned long long user_initiated=0x00FFFFFFULL, latency_critical=0xFF00000000ULL;
    void *activity=((SendActivity)send)(info,sel("beginActivityWithOptions:reason:"),
                                        user_initiated|latency_critical,reason);
    if (activity) ((Send0)send)(activity,sel("retain"));
}
uintptr_t bb_thread_stack_top(void) { return (uintptr_t)pthread_get_stackaddr_np(pthread_self()); }
void bb_thread_cpu_time(struct timeval *user, struct timeval *system) {
    thread_basic_info_data_t info;
    mach_msg_type_number_t count=THREAD_BASIC_INFO_COUNT;
    mach_port_t thread=mach_thread_self();
    memset(&info,0,sizeof(info));
    thread_info(thread,THREAD_BASIC_INFO,(thread_info_t)&info,&count);
    mach_port_deallocate(mach_task_self(),thread);
    *user=(struct timeval){info.user_time.seconds,info.user_time.microseconds};
    *system=(struct timeval){info.system_time.seconds,info.system_time.microseconds};
}
void bb_close_from(int first) {
    const int last=getdtablesize();
    for (int fd=first; fd<last; ++fd) close(fd);
}
/* Calls visit(thread) for each other thread with a pthread; stops when it returns nonzero. */
static uint64_t each_thread(int (*visit)(pthread_t, const void *), const void *context) {
    thread_act_array_t list; mach_msg_type_number_t count=0;
    if (task_threads(mach_task_self(),&list,&count)!=KERN_SUCCESS) return 0;
    const pthread_t self=pthread_self();
    uint64_t found=0;
    for (mach_msg_type_number_t i=0;i<count;++i) {
        pthread_t thread=pthread_from_mach_thread_np(list[i]);
        if (!found && thread && thread!=self && visit(thread,context)) found=(uint64_t)(uintptr_t)thread;
        mach_port_deallocate(mach_task_self(),list[i]);
    }
    vm_deallocate(mach_task_self(),(vm_address_t)list,count*sizeof(*list));
    return found;
}
static int named(pthread_t thread, const void *name) {
    char text[64]={0};
    pthread_getname_np(thread,text,sizeof(text));
    return !strncmp(text,name,strlen(name));
}
uint64_t bb_find_thread(const char *name) { return each_thread(named,name); }
int bb_signal_thread(uint64_t thread, int sig) { return pthread_kill((pthread_t)(uintptr_t)thread,sig); }
static int signal_one(pthread_t thread, const void *context) {
    const unsigned *args=context;
    pthread_kill(thread,(int)args[0]);
    usleep(args[1]);
    return 0;
}
void bb_signal_other_threads(int sig, unsigned pause_us) {
    const unsigned args[2]={(unsigned)sig,pause_us};
    each_thread(signal_one,args);
}
/* macOS keeps its own thread data at GS (the TSD array) and gives no way to move it. The guest
 * TCB pointer goes into a pthread key's slot of that array instead, and the rewritten loads read
 * gs:[key*8] - the same 9-byte instruction with a different displacement. */
static pthread_key_t guest_tls_key;
static pthread_once_t guest_tls_once=PTHREAD_ONCE_INIT;
static void guest_tls_create(void) {
    if (pthread_key_create(&guest_tls_key,NULL) || guest_tls_key>=512) {
        fputs("STOP: no TSD slot for the guest thread pointer\n",stderr); exit(21);
    }
}
void bb_guest_tls_set(void *tcb) {
    pthread_once(&guest_tls_once,guest_tls_create);
    if (pthread_setspecific(guest_tls_key,tcb)) { fputs("STOP: pthread_setspecific (guest TCB)\n",stderr); exit(21); }
}
uint32_t bb_guest_tls_displacement(void) {
    pthread_once(&guest_tls_once,guest_tls_create);
    return (uint32_t)guest_tls_key*8;
}

/* ---- The runtime's heap below 1 TiB ----
 * Linux keeps the whole host heap low (the non-PIE brk heap); macOS's allocator places it at
 * 0x7f..., beyond the 40 bits the game keeps of the pointers it is given (thread handles, TLS
 * blocks, mutexes). The runtime's C code allocates here instead (runtime_heap.h). Blocks are
 * power-of-two classes with free lists, from 64 MiB chunks of the low range; nothing goes back
 * to the system. Pointers outside the low range belong to the system allocator (strdup, ...). */
typedef struct { uint32_t cls, offset; uint64_t size; } HeapHeader; /* before each block */
_Static_assert(sizeof(HeapHeader)==16,"heap blocks stay 16-byte aligned");
#define HEAP_CLASSES 48
#define HEAP_ALIGNED UINT32_C(0xffffffff) /* header of an aligned_alloc block inside a larger one */
#define HEAP_CHUNK (UINT64_C(64) << 20)
static os_unfair_lock heap_lock=OS_UNFAIR_LOCK_INIT;
static void *heap_free[HEAP_CLASSES];
static unsigned char *chunk_at, *chunk_end;
static int heap_owns(const void *p) { return in_range((uintptr_t)p,1,BB_LOW_MIN,BB_LOW_MAX); }
static unsigned heap_class(size_t total) {
    unsigned c=4;
    while (((size_t)1<<c)<total) ++c;
    return c;
}
void *bb_low_malloc(size_t size) {
    if (size>(SIZE_MAX>>2)) { errno=ENOMEM; return NULL; }
    const unsigned c=heap_class(size+sizeof(HeapHeader));
    const size_t block=(size_t)1<<c;
    HeapHeader *h=NULL;
    os_unfair_lock_lock(&heap_lock);
    if (c<HEAP_CLASSES && heap_free[c]) {
        h=heap_free[c];
        memcpy(&heap_free[c],(unsigned char *)h+sizeof(HeapHeader),sizeof(void *));
    } else if (block>=HEAP_CHUNK) {
        h=bb_low_map(block,PROT_READ|PROT_WRITE);
    } else {
        if (!chunk_at || (size_t)(chunk_end-chunk_at)<block) {
            chunk_at=bb_low_map(HEAP_CHUNK,PROT_READ|PROT_WRITE);
            chunk_end=chunk_at ? chunk_at+HEAP_CHUNK : NULL;
        }
        if (chunk_at) { h=(HeapHeader *)chunk_at; chunk_at+=block; }
    }
    os_unfair_lock_unlock(&heap_lock);
    if (!h) { errno=ENOMEM; return NULL; }
    h->cls=c; h->offset=0; h->size=size;
    return h+1;
}
void bb_low_free(void *p) {
    if (!p) return;
    if (!heap_owns(p)) { free(p); return; }
    HeapHeader *h=(HeapHeader *)p-1;
    if (h->cls==HEAP_ALIGNED) { bb_low_free((unsigned char *)p-h->offset); return; }
    if (h->cls>=HEAP_CLASSES) { fputs("bbport: invalid free of a low heap block\n",stderr); abort(); }
    os_unfair_lock_lock(&heap_lock);
    memcpy(p,&heap_free[h->cls],sizeof(void *));
    heap_free[h->cls]=h;
    os_unfair_lock_unlock(&heap_lock);
}
static size_t usable(void *p) {
    HeapHeader *h=(HeapHeader *)p-1;
    if (h->cls==HEAP_ALIGNED) return h->size;
    return ((size_t)1<<h->cls)-sizeof(HeapHeader);
}
void *bb_low_calloc(size_t count, size_t size) {
    if (size && count>SIZE_MAX/size) { errno=ENOMEM; return NULL; }
    void *p=bb_low_malloc(count*size);
    if (p) memset(p,0,count*size); /* reused blocks are not clean */
    return p;
}
void *bb_low_realloc(void *p, size_t size) {
    if (!p) return bb_low_malloc(size);
    if (!heap_owns(p)) return realloc(p,size);
    const size_t room=usable(p);
    if (size<=room && ((HeapHeader *)p-1)->cls!=HEAP_ALIGNED) { ((HeapHeader *)p-1)->size=size; return p; }
    void *q=bb_low_malloc(size);
    if (!q) return NULL;
    memcpy(q,p,size<room ? size : room);
    bb_low_free(p);
    return q;
}
void *bb_low_aligned_alloc(size_t alignment, size_t size) {
    if (!alignment || (alignment&(alignment-1))) { errno=EINVAL; return NULL; }
    if (alignment<=16) return bb_low_malloc(size);
    if (size>SIZE_MAX-alignment) { errno=ENOMEM; return NULL; }
    unsigned char *raw=bb_low_malloc(size+alignment);
    if (!raw) return NULL;
    unsigned char *p=(unsigned char *)(((uintptr_t)raw+alignment-1)&~(uintptr_t)(alignment-1));
    if (p==raw) return p;
    HeapHeader *h=(HeapHeader *)p-1; /* p-raw >= 16: both are 16-byte aligned */
    h->cls=HEAP_ALIGNED; h->offset=(uint32_t)(p-raw); h->size=size;
    return p;
}
#endif
