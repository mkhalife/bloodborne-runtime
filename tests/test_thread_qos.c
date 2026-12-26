/* Unit tests for selective guest thread QoS classification (src/platform.c).
 * Verifies interactive, worker (default), and background (utility) tiers under BB_SELECTIVE_QOS=1,
 * env overrides (BB_WORKER_QOS, BB_BG_QOS), and fallback when BB_SELECTIVE_QOS=0. */
#include "platform.h"

#include <assert.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>

static qos_class_t attr_qos(const char *name) {
    pthread_attr_t attr;
    assert(pthread_attr_init(&attr) == 0);
    bb_guest_thread_qos_attr(&attr, name);
    qos_class_t qos = QOS_CLASS_UNSPECIFIED;
    int rel = 0;
    assert(pthread_attr_get_qos_class_np(&attr, &qos, &rel) == 0);
    assert(pthread_attr_destroy(&attr) == 0);
    return qos;
}

static void clear_qos_env(void) {
    unsetenv("BB_SELECTIVE_QOS");
    unsetenv("BB_FMOD_QOS");
    unsetenv("BB_HAVOK_QOS");
    unsetenv("BB_FRAME_WORKER_QOS");
    unsetenv("BB_WORKER_QOS");
    unsetenv("BB_BG_QOS");
    unsetenv("BB_THREAD_QOS");
}

int main(void) {
    /* 1. Default selective QoS classification. */
    clear_qos_env();
    assert(setenv("BB_SELECTIVE_QOS", "1", 1) == 0);

    static const char *const interactive[] = {"GXRender", "GXRender0", "FMOD", "FMOD stream thread"};
    for (size_t i = 0; i < sizeof(interactive) / sizeof(interactive[0]); ++i) {
        assert(attr_qos(interactive[i]) == QOS_CLASS_USER_INTERACTIVE);
    }

    static const char *const workers[] = {
        "HavokWorker0", "GXWorker0", "SpCloth0", "CSCloth0", "CSChrThread0",
        "FD4JobWorker0", "EzWorkPool_0", "CSChrBackInitialize0", "FrpgSaveLoadMan", "Core.Res.0",
    };
    for (size_t i = 0; i < sizeof(workers) / sizeof(workers[0]); ++i) {
        assert(attr_qos(workers[i]) == QOS_CLASS_DEFAULT);
    }

    static const char *const background[] = {
        "Core.Logging", "NexusRevolution", "CSTrophy", "DLUserPreference",
        "SLSession", "MOMainThread", "FaceGenMan", NULL,
    };
    for (size_t i = 0; i < sizeof(background) / sizeof(background[0]); ++i) {
        assert(attr_qos(background[i]) == QOS_CLASS_UTILITY);
    }

    /* 2. Env overrides for worker and background tiers. */
    assert(setenv("BB_WORKER_QOS", "initiated", 1) == 0);
    assert(setenv("BB_BG_QOS", "background", 1) == 0);
    assert(attr_qos("GXRender") == QOS_CLASS_USER_INTERACTIVE);
    assert(attr_qos("FMOD") == QOS_CLASS_USER_INTERACTIVE);
    assert(attr_qos("HavokWorker0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("GXWorker0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("SpCloth0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("CSCloth0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("CSChrThread0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("FD4JobWorker0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("EzWorkPool_0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("CSChrBackInitialize0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("FrpgSaveLoadMan") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("Core.Res.0") == QOS_CLASS_USER_INITIATED);
    assert(setenv("BB_HAVOK_QOS", "utility", 1) == 0);
    assert(attr_qos("HavokWorker0") == QOS_CLASS_UTILITY);
    unsetenv("BB_HAVOK_QOS");
    assert(attr_qos("Core.Logging") == QOS_CLASS_BACKGROUND);
    assert(attr_qos("FaceGenMan") == QOS_CLASS_BACKGROUND);
    assert(attr_qos(NULL) == QOS_CLASS_BACKGROUND);

    /* 2b. BB_FRAME_WORKER_QOS promotes frame-critical workers without moving asset/job workers. */
    clear_qos_env();
    assert(setenv("BB_SELECTIVE_QOS", "1", 1) == 0);
    assert(setenv("BB_FRAME_WORKER_QOS", "initiated", 1) == 0);
    assert(attr_qos("GXWorker0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("SpCloth0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("CSCloth0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("CSChrThread0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("HavokWorker0") == QOS_CLASS_USER_INITIATED);
    assert(attr_qos("FD4JobWorker0") == QOS_CLASS_DEFAULT);
    assert(attr_qos("EzWorkPool_0") == QOS_CLASS_DEFAULT);
    assert(attr_qos("CSChrBackInitialize0") == QOS_CLASS_DEFAULT);
    assert(attr_qos("FrpgSaveLoadMan") == QOS_CLASS_DEFAULT);
    assert(attr_qos("Core.Res.0") == QOS_CLASS_DEFAULT);
    assert(setenv("BB_HAVOK_QOS", "interactive", 1) == 0);
    assert(attr_qos("HavokWorker0") == QOS_CLASS_USER_INTERACTIVE);
    assert(attr_qos("GXWorker0") == QOS_CLASS_USER_INITIATED);

    /* 3. BB_SELECTIVE_QOS=0 falls back to BB_THREAD_QOS (BB_THREAD_QOS is cached on first call). */
    clear_qos_env();
    assert(setenv("BB_SELECTIVE_QOS", "0", 1) == 0);
    assert(setenv("BB_THREAD_QOS", "interactive", 1) == 0);
    assert(attr_qos("Core.Logging") == QOS_CLASS_USER_INTERACTIVE);
    assert(attr_qos("FD4JobWorker0") == QOS_CLASS_USER_INTERACTIVE);
    clear_qos_env();

    printf("thread-qos-test: OK\n");
    return 0;
}
