/* Verifies bb_dump_threads_state() lists a sibling thread blocked in a condvar with a backtrace. */
#include "platform.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int ready = 0;
static int stop = 0;

static void *sleeper(void *unused) {
    (void)unused;
    bb_set_thread_name("test:sleeper");
    pthread_mutex_lock(&mu);
    ready = 1;
    pthread_cond_signal(&cv);
    while (!stop) {
        pthread_cond_wait(&cv, &mu);
    }
    pthread_mutex_unlock(&mu);
    return NULL;
}

int main(void) {
    pthread_t th;
    assert(pthread_create(&th, NULL, sleeper, NULL) == 0);
    pthread_mutex_lock(&mu);
    while (!ready) {
        pthread_cond_wait(&cv, &mu);
    }
    pthread_mutex_unlock(&mu);

    FILE *cap = tmpfile();
    assert(cap != NULL);
    fflush(stdout);
    const int saved_stdout = dup(STDOUT_FILENO);
    assert(saved_stdout >= 0);
    assert(dup2(fileno(cap), STDOUT_FILENO) >= 0);

    bb_dump_threads_state();

    fflush(stdout);
    assert(dup2(saved_stdout, STDOUT_FILENO) >= 0);
    close(saved_stdout);

    char buf[65536];
    rewind(cap);
    const size_t n = fread(buf, 1, sizeof(buf) - 1, cap);
    buf[n] = '\0';
    fclose(cap);

    const char *line = strstr(buf, "name='test:sleeper'");
    assert(line != NULL);
#if defined(__aarch64__)
    const char *bt = strstr(line, "bt=[");
    const char *nl = strchr(line, '\n');
    assert(bt != NULL && (!nl || bt < nl));
    assert(strncmp(bt, "bt=[0x", 6) == 0);
#endif

    pthread_mutex_lock(&mu);
    stop = 1;
    pthread_cond_signal(&cv);
    pthread_mutex_unlock(&mu);
    assert(pthread_join(th, NULL) == 0);
    puts("dump-threads test passed");
    return 0;
}
