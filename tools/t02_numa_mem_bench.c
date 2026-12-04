// T0.2: Per-NUMA memory layout, 2MiB HugePages vs MADV_HUGEPAGE+MADV_POPULATE_WRITE,
// and SIGKILL recovery verification for XFlare on 8-NUMA NPS4 (377 GiB DDR5).
#define _GNU_SOURCE
#include <errno.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    int node;
    size_t expert_bytes;
    size_t extra_bytes;
    int use_hugetlb;
    double elapsed_s;
    int err;
    void *expert_ptr;
    void *extra_ptr;
} NodeTask;

static void *alloc_node_worker(void *arg) {
    NodeTask *t = (NodeTask *)arg;
    // Pin thread to this NUMA node
    if (numa_run_on_node(t->node) != 0) {
        t->err = errno;
        return NULL;
    }
    double t0 = now_s();
    unsigned long mask = 1UL << t->node;

    // 1. Allocate expert shard
    if (t->expert_bytes > 0) {
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
        if (t->use_hugetlb) {
            flags |= MAP_HUGETLB | MAP_HUGE_2MB;
        }
        // Align to 2 MiB by over-allocating 2 MiB when using THP
        size_t map_len = t->use_hugetlb ? t->expert_bytes : (t->expert_bytes + (2UL << 20));
        void *raw = mmap(NULL, map_len, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (raw == MAP_FAILED) {
            t->err = errno;
            return NULL;
        }
        void *p = raw;
        if (!t->use_hugetlb) {
            uintptr_t addr = (uintptr_t)raw;
            uintptr_t aligned = (addr + (2UL << 20) - 1) & ~((2UL << 20) - 1);
            p = (void *)aligned;
        }
        if (mbind(p, t->expert_bytes, MPOL_BIND, &mask, 64, MPOL_MF_STRICT) != 0) {
            t->err = errno;
            return NULL;
        }
        if (!t->use_hugetlb) {
            if (madvise(p, t->expert_bytes, MADV_HUGEPAGE) != 0) {
                t->err = errno;
                return NULL;
            }
            if (madvise(p, t->expert_bytes, MADV_POPULATE_WRITE) != 0) {
                // Fallback manual 2MiB stride touch
                volatile char *c = (volatile char *)p;
                for (size_t off = 0; off < t->expert_bytes; off += 4096) c[off] = 1;
            }
        } else {
            volatile char *c = (volatile char *)p;
            for (size_t off = 0; off < t->expert_bytes; off += (2UL << 20)) c[off] = 1;
        }
        t->expert_ptr = p;
    }

    // 2. Allocate non-expert node-local buffers (mailboxes, residual ring, Selene/Engram)
    if (t->extra_bytes > 0) {
        size_t map_len = t->extra_bytes + (2UL << 20);
        void *raw = mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            t->err = errno;
            return NULL;
        }
        uintptr_t aligned = ((uintptr_t)raw + (2UL << 20) - 1) & ~((2UL << 20) - 1);
        void *p = (void *)aligned;
        if (mbind(p, t->extra_bytes, MPOL_BIND, &mask, 64, MPOL_MF_STRICT) != 0) {
            t->err = errno;
            return NULL;
        }
        madvise(p, t->extra_bytes, MADV_HUGEPAGE);
        if (madvise(p, t->extra_bytes, MADV_POPULATE_WRITE) != 0) {
            volatile char *c = (volatile char *)p;
            for (size_t off = 0; off < t->extra_bytes; off += 4096) c[off] = 1;
        }
        t->extra_ptr = p;
    }

    t->elapsed_s = now_s() - t0;
    return NULL;
}

int main(int argc, char **argv) {
    int use_hugetlb = (argc > 1 && strcmp(argv[1], "hugetlb") == 0);
    int hold_sec = (argc > 2) ? atoi(argv[2]) : 0;

    // v0.4 per-NUMA placement budget (2 MiB aligned):
    // Experts: 33.625 GiB (17216 * 2 MiB) per node x 8 = 269.0 GiB
    // Node 0 extra: 0.80 GiB (mailboxes + DMA + embed/pred shard)
    // Node 1..3 extra: 1.67 GiB residual ring + 6.00 GiB Selene/Engram = 7.67 GiB
    // Node 4..7 extra: 6.00 GiB Selene/Engram
    const size_t expert_per_node = 17216UL * (2UL << 20);  // 33.625 GiB
    const size_t extra_mb[8] = {820, 7854, 7854, 7854, 6144, 6144, 6144, 6144};

    NodeTask tasks[8];
    pthread_t th[8];
    double t0 = now_s();
    for (int n = 0; n < 8; n++) {
        memset(&tasks[n], 0, sizeof(tasks[n]));
        tasks[n].node = n;
        tasks[n].expert_bytes = expert_per_node;
        tasks[n].extra_bytes = (extra_mb[n] / 2) * (2UL << 20);
        tasks[n].use_hugetlb = use_hugetlb;
        pthread_create(&th[n], NULL, alloc_node_worker, &tasks[n]);
    }
    int failed = 0;
    for (int n = 0; n < 8; n++) {
        pthread_join(th[n], NULL);
        if (tasks[n].err != 0) {
            fprintf(stderr, "NODE %d FAILED: errno=%d (%s)\n", n, tasks[n].err, strerror(tasks[n].err));
            failed = 1;
        }
    }
    double wall = now_s() - t0;
    printf("MODE=%s WALL_S=%.3f FAILED=%d\n", use_hugetlb ? "hugetlb" : "thp_madvise", wall, failed);
    for (int n = 0; n < 8; n++) {
        printf("  node=%d expert_gib=%.3f extra_gib=%.3f time_s=%.3f err=%d\n",
               n, tasks[n].expert_bytes / (double)(1ULL << 30),
               tasks[n].extra_bytes / (double)(1ULL << 30),
               tasks[n].elapsed_s, tasks[n].err);
    }
    fflush(stdout);
    if (failed) return 1;
    if (hold_sec > 0) {
        printf("READY_PID=%d\n", getpid());
        fflush(stdout);
        sleep(hold_sec);
    }
    return 0;
}
