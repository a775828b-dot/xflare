// T0.5: SM120 Static CUDA Graph Node-0 Mapped-Host Mailbox Round-Trip & Hardware Timeout Self-Recovery
// Compile: nvcc -O3 -arch=sm_120a -Xcompiler -pthread t05_mailbox_bench.cu -lnuma -o t05_mailbox_bench

#include <cuda_runtime.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

static constexpr int MAX_T = 8;
static constexpr int H = 5120;
static constexpr int NUM_NODES = 8;
static constexpr int H_PER_NODE = H / NUM_NODES; // 640 disjoint FP32 cols per NUMA node

struct alignas(64) HybridLayerMailbox {
    volatile uint64_t doorbell_seq;
    char pad0[56];
    volatile uint64_t done_seq;
    char pad1[56];
    volatile uint32_t abort_flag;      // 0=ok, 1=gpu_timeout, 2=host_fault
    volatile uint32_t token_count;
    volatile uint32_t payload_mode;    // 0=empty ping, 1=full 6-token payload checksum
    volatile uint32_t last_status;     // 0=ok, 1=timeout_aborted
    char pad2[48];
    uint8_t x_mxfp8[MAX_T * H];
    float cpu_partial_out[MAX_T * H];
};

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const volatile uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const volatile uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_release_sys_u64(volatile uint64_t* ptr, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(v));
}

__device__ __forceinline__ void st_release_sys_u32(volatile uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

// Graph Node 1: dispatch_kernel writes payload into Node-0 Mapped-Host and rings doorbell
__global__ void hybrid_dispatch_kernel(
    HybridLayerMailbox* mbox,
    uint64_t* d_step_seq,
    const uint8_t* d_x_mxfp8,
    uint32_t token_count,
    uint32_t payload_mode)
{
    uint64_t seq = *d_step_seq;
    if (payload_mode != 0) {
        int nbytes = token_count * H;
        int tid = threadIdx.x;
        // Vectorized 16B zero-copy write into mapped-host
        int n16 = nbytes / 16;
        const int4* src = reinterpret_cast<const int4*>(d_x_mxfp8);
        int4* dst = reinterpret_cast<int4*>(mbox->x_mxfp8);
        for (int i = tid; i < n16; i += blockDim.x) {
            dst[i] = src[i];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        mbox->token_count = token_count;
        mbox->payload_mode = payload_mode;
        __threadfence_system();
        st_release_sys_u64(&mbox->doorbell_seq, seq);
    }
}

// Graph Node 2: combine_wait_kernel spin-waits with hardware globaltimer timeout + reads output
__global__ void hybrid_combine_wait_kernel(
    HybridLayerMailbox* mbox,
    const uint64_t* d_step_seq,
    float* d_out,
    uint64_t timeout_ns,
    uint64_t* d_elapsed_ns_out)
{
    __shared__ uint32_t s_aborted;
    uint64_t seq = *d_step_seq;
    if (threadIdx.x == 0) {
        uint64_t t0 = read_globaltimer_ns();
        uint32_t aborted = 0;
        uint32_t spins = 0;
        while (ld_acquire_sys_u64(&mbox->done_seq) < seq) {
            if (ld_acquire_sys_u32(&mbox->abort_flag) != 0) {
                aborted = 2;
                break;
            }
            if ((++spins & 0x3FFu) == 0) {
                uint64_t now = read_globaltimer_ns();
                if (now - t0 >= timeout_ns) {
                    st_release_sys_u32(&mbox->abort_flag, 1);
                    aborted = 1;
                    break;
                }
            }
            __nanosleep(64);
        }
        uint64_t t1 = read_globaltimer_ns();
        if (d_elapsed_ns_out) *d_elapsed_ns_out = (t1 - t0);
        mbox->last_status = aborted;
        s_aborted = aborted;
    }
    __syncthreads();

    if (s_aborted == 0 && mbox->payload_mode != 0) {
        int nfloats = mbox->token_count * H;
        int n4 = nfloats / 4;
        const float4* src = reinterpret_cast<const float4*>(mbox->cpu_partial_out);
        float4* dst = reinterpret_cast<float4*>(d_out);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

struct alignas(64) NodeFlag {
    std::atomic<uint64_t> seq{0};
};

struct HostResponder {
    HybridLayerMailbox* mbox;
    std::atomic<bool> stop{false};
    std::atomic<bool> inject_hang{false};
    std::atomic<uint64_t> active_job{0};
    NodeFlag node_done[NUM_NODES];
    std::vector<std::thread> workers;
    std::thread dispatcher;

    void start() {
        // 8 NUMA node leaders (1 per CCD, pinned to first CPU of each node)
        for (int n = 0; n < NUM_NODES; n++) {
            workers.emplace_back([this, n]() {
                numa_run_on_node(n);
                uint64_t last = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    uint64_t seq = active_job.load(std::memory_order_acquire);
                    if (seq == last) {
                        __builtin_ia32_pause();
                        continue;
                    }
                    last = seq;
                    if (mbox->payload_mode != 0) {
                        uint32_t tc = mbox->token_count;
                        int col0 = n * H_PER_NODE;
                        float val = (float)(seq & 0xFF) + (float)n * 0.1f;
                        for (uint32_t t = 0; t < tc; t++) {
                            float* dst = &mbox->cpu_partial_out[t * H + col0];
                            // Disjoint write of 640 FP32 cols (no locks, no cross-socket write conflict!)
                            uint8_t tag = mbox->x_mxfp8[t * H + col0];
                            float outv = val + (float)tag;
                            for (int c = 0; c < H_PER_NODE; c++) dst[c] = outv;
                        }
                    }
                    node_done[n].seq.store(seq, std::memory_order_release);
                }
            });
        }
        // Dispatcher pinned on Node 0
        dispatcher = std::thread([this]() {
            numa_run_on_node(0);
            uint64_t last = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                uint64_t seq = __atomic_load_n(&mbox->doorbell_seq, __ATOMIC_ACQUIRE);
                if (seq == last) {
                    __builtin_ia32_pause();
                    continue;
                }
                if (inject_hang.load(std::memory_order_acquire)) {
                    // Simulate hung CPU thread until GPU times out and sets abort_flag
                    while (inject_hang.load(std::memory_order_acquire) && !stop.load(std::memory_order_relaxed)) {
                        __builtin_ia32_pause();
                    }
                    last = seq;
                    continue;
                }
                last = seq;
                active_job.store(seq, std::memory_order_release);
                for (int n = 0; n < NUM_NODES; n++) {
                    while (node_done[n].seq.load(std::memory_order_acquire) < seq) {
                        __builtin_ia32_pause();
                    }
                }
                __atomic_store_n(&mbox->done_seq, seq, __ATOMIC_RELEASE);
            }
        });
    }

    void shutdown() {
        stop.store(true, std::memory_order_release);
        inject_hang.store(false, std::memory_order_release);
        if (dispatcher.joinable()) dispatcher.join();
        for (auto& w : workers) if (w.joinable()) w.join();
    }
};

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

int main() {
    CK(cudaSetDevice(0));
    numa_run_on_node(0);

    HybridLayerMailbox* mbox = nullptr;
    CK(cudaHostAlloc(&mbox, sizeof(HybridLayerMailbox), cudaHostAllocMapped));
    memset(mbox, 0, sizeof(HybridLayerMailbox));
    HybridLayerMailbox* d_mbox = nullptr;
    CK(cudaHostGetDevicePointer(&d_mbox, mbox, 0));

    uint64_t *d_step_seq = nullptr, *d_elapsed_ns = nullptr;
    uint8_t* d_x = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_step_seq, sizeof(uint64_t)));
    CK(cudaMalloc(&d_elapsed_ns, sizeof(uint64_t)));
    CK(cudaMalloc(&d_x, MAX_T * H));
    CK(cudaMalloc(&d_out, MAX_T * H * sizeof(float)));
    CK(cudaMemset(d_x, 7, MAX_T * H));

    cudaStream_t stream;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    HostResponder host{mbox};
    host.start();

    // Helper to capture and instantiate static CUDA graph for given mode & timeout
    auto build_graph = [&](uint32_t token_count, uint32_t payload_mode, uint64_t timeout_ns) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        hybrid_dispatch_kernel<<<1, 256, 0, stream>>>(d_mbox, d_step_seq, d_x, token_count, payload_mode);
        hybrid_combine_wait_kernel<<<1, 256, 0, stream>>>(d_mbox, d_step_seq, d_out, timeout_ns, d_elapsed_ns);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        CK(cudaGraphDestroy(graph));
        return exec;
    };

    uint64_t seq = 0;
    auto launch_step = [&](cudaGraphExec_t exec) -> double {
        seq++;
        CK(cudaMemcpyAsync(d_step_seq, &seq, sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        uint64_t ns = 0;
        CK(cudaMemcpy(&ns, d_elapsed_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return (double)ns * 1e-3; // us
    };

    // ---- Test 1: Empty Round-Trip Latency (10,000 graph launches) ----
    cudaGraphExec_t g_ping = build_graph(6, 0, 5000000000ULL);
    for (int i = 0; i < 500; i++) launch_step(g_ping);
    std::vector<double> lat_us;
    lat_us.reserve(10000);
    for (int i = 0; i < 10000; i++) lat_us.push_back(launch_step(g_ping));
    std::sort(lat_us.begin(), lat_us.end());
    printf("[T0.5 EMPTY ROUND-TRIP 10k] p50=%.2f us, p95=%.2f us, p99=%.2f us, max=%.2f us (gate <= 8 us)\n",
           lat_us[5000], lat_us[9500], lat_us[9900], lat_us.back());

    // ---- Test 2: Full 6-token Payload Stress Test (100,000 iterations, checksum verified) ----
    cudaGraphExec_t g_full = build_graph(6, 1, 5000000000ULL);
    std::vector<double> full_us;
    full_us.reserve(100000);
    for (int i = 0; i < 100000; i++) full_us.push_back(launch_step(g_full));
    std::vector<float> h_out(6 * H);
    CK(cudaMemcpy(h_out.data(), d_out, 6 * H * sizeof(float), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int n = 0; n < NUM_NODES; n++) {
        float expect = (float)(seq & 0xFF) + (float)n * 0.1f + 7.0f;
        if (fabsf(h_out[n * H_PER_NODE] - expect) > 1e-4f) bad++;
    }
    std::sort(full_us.begin(), full_us.end());
    printf("[T0.5 FULL 6-TOK 100k STRESS] p50=%.2f us, p95=%.2f us, p99=%.2f us, checksum_bad=%d, status=%u\n",
           full_us[50000], full_us[95000], full_us[99000], bad, mbox->last_status);

    // ---- Test 3: Hardware Timeout Self-Recovery under Simulated CPU Hang ----
    cudaGraphExec_t g_to = build_graph(6, 0, 50000000ULL); // 50 ms timeout
    host.inject_hang.store(true, std::memory_order_release);
    double hang_us = launch_step(g_to);
    uint32_t ab = mbox->abort_flag;
    uint32_t st = mbox->last_status;
    printf("[T0.5 FAULT INJECTION] hang_elapsed=%.2f ms, abort_flag=%u, last_status=%u (expect ~50ms, 1, 1)\n",
           hang_us / 1000.0, ab, st);

    // Host clears fault and resumes; re-launch exact same static CUDA graph to verify zero GPU wedge!
    host.inject_hang.store(false, std::memory_order_release);
    __atomic_store_n(&mbox->abort_flag, 0u, __ATOMIC_RELEASE);
    double rec_us = launch_step(g_to);
    printf("[T0.5 POST-RECOVERY] elapsed=%.2f us, abort_flag=%u, last_status=%u (expect <10us, 0, 0)\n",
           rec_us, mbox->abort_flag, mbox->last_status);

    int pass = (lat_us[5000] <= 8.0) && (bad == 0) && (ab == 1) && (st == 1) && (mbox->last_status == 0);
    printf("T0.5_RESULT=%s\n", pass ? "PASS" : "CHECK_THRESHOLDS");

    host.shutdown();
    CK(cudaGraphExecDestroy(g_ping));
    CK(cudaGraphExecDestroy(g_full));
    CK(cudaGraphExecDestroy(g_to));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_step_seq));
    CK(cudaFree(d_elapsed_ns));
    CK(cudaFree(d_x));
    CK(cudaFree(d_out));
    CK(cudaFreeHost(mbox));
    return pass ? 0 : 2;
}
