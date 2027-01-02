/* Unit test for background audio pause/mute, multi-port pause, lock-free wait,
 * clean foreground resume (with silence prefill), and shutdown wakeup. */
#define _GNU_SOURCE
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Minimal SDL3 audio stream mock (verifies pause/clear/prefill/resume ordering) ---- */
typedef struct FakeStream {
    int id;
    int paused;
    int cleared;
    int prefill_bytes;
    int resume_order_ok;
    int last_op; /* 1=pause, 2=clear, 3=put, 4=resume */
} FakeStream;

static FakeStream g_streams[25];
static int g_next_stream = 0;

int SDL_InitSubSystem(uint32_t flags) { (void)flags; return 1; }
const char *SDL_GetCurrentAudioDriver(void) { return "mock"; }
const char *SDL_GetError(void) { return "none"; }
typedef struct { int format; int channels; int freq; } FakeSpec;
void *SDL_OpenAudioDeviceStream(uint32_t dev, const void *spec, void *cb, void *ud) {
    (void)dev; (void)spec; (void)cb; (void)ud;
    FakeStream *s = &g_streams[g_next_stream];
    memset(s, 0, sizeof(*s));
    s->id = g_next_stream++;
    return s;
}
int SDL_PauseAudioStreamDevice(void *stream) {
    FakeStream *s = (FakeStream *)stream;
    s->paused = 1;
    s->last_op = 1;
    return 1;
}
int SDL_ClearAudioStream(void *stream) {
    FakeStream *s = (FakeStream *)stream;
    s->cleared = 1;
    s->prefill_bytes = 0;
    s->last_op = 2;
    return 1;
}
int SDL_PutAudioStreamData(void *stream, const void *buf, int len) {
    (void)buf;
    FakeStream *s = (FakeStream *)stream;
    if (s->paused && s->last_op >= 2) {
        s->prefill_bytes += len;
    }
    s->last_op = 3;
    return 1;
}
int SDL_ResumeAudioStreamDevice(void *stream) {
    FakeStream *s = (FakeStream *)stream;
    if (s->paused && s->cleared && s->prefill_bytes > 0) {
        s->resume_order_ok = 1;
    }
    s->paused = 0;
    s->last_op = 4;
    return 1;
}
int SDL_GetAudioStreamQueued(void *stream) {
    (void)stream;
    return 4096;
}
void SDL_DestroyAudioStream(void *stream) { (void)stream; }

/* ---- Minimal platform background/foreground primitives ---- */
static pthread_mutex_t g_bg_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_bg_cv = PTHREAD_COND_INITIALIZER;
static atomic_int g_bg = 0;
static atomic_int g_shutdown = 0;
static atomic_int g_waiters = 0;

void bb_app_set_backgrounded(int bg) {
    pthread_mutex_lock(&g_bg_mu);
    const int prev = atomic_exchange_explicit(&g_bg, bg ? 1 : 0, memory_order_release);
    if (prev && !bg) {
        pthread_cond_broadcast(&g_bg_cv);
    }
    pthread_mutex_unlock(&g_bg_mu);
}
void bb_app_wake_foreground(void) {
    pthread_mutex_lock(&g_bg_mu);
    atomic_store_explicit(&g_shutdown, 1, memory_order_release);
    pthread_cond_broadcast(&g_bg_cv);
    pthread_mutex_unlock(&g_bg_mu);
}
int bb_app_is_backgrounded(void) {
    return atomic_load_explicit(&g_bg, memory_order_acquire);
}
void bb_app_wait_foreground(void) {
    if (!atomic_load_explicit(&g_bg, memory_order_acquire) ||
        atomic_load_explicit(&g_shutdown, memory_order_acquire)) {
        return;
    }
    pthread_mutex_lock(&g_bg_mu);
    atomic_fetch_add(&g_waiters, 1);
    while (atomic_load_explicit(&g_bg, memory_order_acquire) &&
           !atomic_load_explicit(&g_shutdown, memory_order_acquire)) {
        pthread_cond_wait(&g_bg_cv, &g_bg_mu);
    }
    atomic_fetch_sub(&g_waiters, 1);
    pthread_mutex_unlock(&g_bg_mu);
}
void bb_sleep_until(uint64_t deadline_ns) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    uint64_t cur = (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
    if (deadline_ns <= cur) return;
    uint64_t d = deadline_ns - cur;
    struct timespec req = { (time_t)(d / 1000000000ULL), (long)(d % 1000000000ULL) };
    nanosleep(&req, NULL);
}

/* Pull in runtime_audio.c directly with SDL3 header redirected to our mock declarations. */
#define BB_AUDIO_TEST_MOCK 1
#define SDL_AUDIO_S16 0x8010
#define SDL_AUDIO_F32 0x8120
#define SDL_INIT_AUDIO 0x00000010u
#define SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK 0xFFFFFFFFu
typedef struct FakeStream SDL_AudioStream;
typedef FakeSpec SDL_AudioSpec;
#include "../src/runtime_audio.c"

uintptr_t runtime_lookup(const RuntimeExport *table, size_t count, const char *name) {
    (void)table; (void)count; (void)name;
    return 0;
}

static atomic_int g_stop_worker = 0;
static atomic_uint g_produced = 0;
static int32_t g_main_handle = 0;
static int32_t g_bgm_handle = 0;

static void *worker_fn(void *arg) {
    (void)arg;
    uint8_t buf[256 * 2 * 2];
    memset(buf, 0, sizeof(buf));
    OutputParam params[2] = {
        { g_main_handle, buf },
        { g_bgm_handle, buf },
    };
    while (!atomic_load(&g_stop_worker)) {
        int32_t r = audio_outputs(params, 2);
        assert(r > 0);
        atomic_fetch_add(&g_produced, 1);
    }
    return NULL;
}

static uint64_t mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static void sleep_ms(int ms) {
    struct timespec req = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&req, NULL);
}

int main(void) {
    assert(audio_init() == 0);
    /* Open main (type 0) and BGM (type 1) ports, 256 frames, 48 kHz, 2ch s16 (format 1). */
    g_main_handle = audio_open(0, 0, 0, 256, 48000, 1);
    g_bgm_handle = audio_open(0, 1, 0, 256, 48000, 1);
    assert(g_main_handle > 0 && g_bgm_handle > 0);
    assert(g_next_stream == 2);

    pthread_t th;
    assert(pthread_create(&th, NULL, worker_fn, NULL) == 0);

    /* 1. Foreground runs at ~187.5 buffers/sec. */
    sleep_ms(120);
    const unsigned fg1 = atomic_load(&g_produced);
    assert(fg1 >= 10);

    /* 2. Background pauses BOTH ports and blocks the worker at 0 buffers/sec with locks released. */
    bb_app_set_backgrounded(1);
    runtime_audio_set_background(1);
    for (int i = 0; i < 50 && atomic_load(&g_waiters) == 0; ++i) sleep_ms(5);
    assert(atomic_load(&g_waiters) == 1);
    assert(g_streams[0].paused == 1);
    assert(g_streams[1].paused == 1);

    /* Concurrent volume/state calls must NOT deadlock while worker is blocked. */
    int32_t vol[8] = { VOLUME_0DB, VOLUME_0DB, VOLUME_0DB, VOLUME_0DB,
                       VOLUME_0DB, VOLUME_0DB, VOLUME_0DB, VOLUME_0DB };
    assert(audio_volume(g_main_handle, 0x3, vol) == 0);
    assert(audio_volume(g_bgm_handle, 0x3, vol) == 0);
    PortState st;
    assert(audio_state(g_main_handle, &st) == 0);
    assert(audio_state(g_bgm_handle, &st) == 0);

    const unsigned before_wait = atomic_load(&g_produced);
    sleep_ms(200);
    assert(atomic_load(&g_produced) == before_wait);

    /* 3. Foreground resumes quickly with silence prefill before resume and no catch-up burst. */
    const uint64_t t0 = mono_ms();
    runtime_audio_set_background(0);
    bb_app_set_backgrounded(0);
    while (atomic_load(&g_produced) == before_wait && (mono_ms() - t0) < 200) sleep_ms(2);
    assert(atomic_load(&g_produced) > before_wait);
    sleep_ms(100);
    const unsigned after_fg = atomic_load(&g_produced) - before_wait;
    assert(after_fg >= 10 && after_fg <= 30); /* ~19 buffers/100ms, no catch-up burst */
    assert(g_streams[0].paused == 0 && g_streams[0].resume_order_ok == 1);
    assert(g_streams[1].paused == 0 && g_streams[1].resume_order_ok == 1);
    assert(g_streams[0].prefill_bytes == 2 * 256 * 2 * 2);
    assert(g_streams[1].prefill_bytes == 2 * 256 * 2 * 2);

    /* 4. Shutdown wakeup unblocks a backgrounded worker cleanly without deadlock. */
    bb_app_set_backgrounded(1);
    runtime_audio_set_background(1);
    for (int i = 0; i < 50 && atomic_load(&g_waiters) == 0; ++i) sleep_ms(5);
    assert(atomic_load(&g_waiters) == 1);
    atomic_store(&g_stop_worker, 1);
    bb_app_wake_foreground();
    assert(pthread_join(th, NULL) == 0);

    assert(audio_close(g_main_handle) == 0);
    assert(audio_close(g_bgm_handle) == 0);
    printf("test_audio_bg_pause: OK\n");
    return 0;
}
