// glibc 2.35 has no strlcpy / strlcat / arc4random: the runtime's fs.c and ldn.c use them
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
size_t strlcpy(char *dst, const char *src, size_t size) {
    size_t n = 0;
    if (size) {
        while (src[n] && n + 1 < size) { dst[n] = src[n]; n++; }
        dst[n] = 0;
    }
    while (src[n]) n++;
    return n;
}
size_t strlcat(char *dst, const char *src, size_t size) {
    size_t d = 0;
    while (d < size && dst[d]) d++;
    size_t n = d;
    if (d < size) {
        while (src[n - d] && n + 1 < size) { dst[n] = src[n - d]; n++; }
        dst[n] = 0;
    }
    while (src[n - d]) n++;
    return n;
}
static unsigned int g4_state;
static int g4_init;
static unsigned int g4_next(void) {
    if (!g4_init) { g4_state = (unsigned int)time(NULL) * 2654435761u + 1; g4_init = 1; }
    unsigned int x = g4_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g4_state = x;
    return x;
}
unsigned int arc4random(void) { return g4_next(); }
void arc4random_buf(void *buf, size_t n) {
    unsigned char *p = buf;
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)(g4_next() >> 24);
}
unsigned int arc4random_uniform(unsigned int upper) { return upper ? g4_next() % upper : 0; }

// heap-corruption reports: a backtrace on SIGABRT (glibc's "double free or corruption")
static void abrt_backtrace(int sig) {
    (void)sig;
    void *bt[32];
    int n = backtrace(bt, 32);
    write(2, "\n=== SIGABRT backtrace ===\n", 27);
    backtrace_symbols_fd(bt, n, 2);
    _exit(97);
}
__attribute__((constructor)) static void abrt_install(void) { signal(SIGABRT, abrt_backtrace); }
