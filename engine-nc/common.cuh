#pragma once
// Shapes of NemoChonk-Nano-95B-A7B and the device helpers every kernel uses.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nc {
constexpr int D = 3072, VOCAB = 262144, LATENT = 768, EXPERT = 4096, N_EXPERT = 512, TOP = 10, DENSE = 12288;
constexpr int GH = 24, GK = 128, GV = 64, HH = 3;                        // GDP heads, key / value width, steps
constexpr int GQ = GH * GK, GKK = GH * HH * GK, GVV = GH * HH * GV;     // 3072, 9216, 4608
constexpr int QKV = GQ + GKK + GVV;                                     // 16896 conv channels
constexpr int GDP_LAYERS = 32, DSA_LAYERS = 8;
constexpr int AH = 16, AD = 256, IH = 4, ID = 128, TOPK = 2048;         // sparse MQA and its indexer
constexpr int PAGE = 256;                    // context cells per page of the KV pool
constexpr int HOST_CELL_BIT = 1 << 30;       // bit tag in attend cell lists for zero-copy host-RAM KV cells
constexpr int KV_CODES = AD * 3 / 4;         // 6-bit codes of one 256-wide vector: 192 bytes
constexpr int STEP_ROWS = 16;                // max rows of a decode step (up to 4 users x 4 rows)
constexpr int MAX_DRAFTS = 3;                // MTP draft depth
constexpr int MTP_WIN = TOPK;                // MTP ring KV window (2048 cells -> no indexer needed)
constexpr int MTP_VOCAB = 131072;            // contiguous frequency-ordered Tekken prefix (~97% coverage, 0.35 ms/draft)
constexpr int BLOCK_ROWS = 1024;             // rows of a prompt block
constexpr int ATTN_ROWS = 8;                 // rows scored and attended at once
constexpr int TC_TILE = 64;                  // KV cells per WMMA attention tile
constexpr int TC_TILES = TOPK / TC_TILE;     // 32 tiles for 2048 cells
constexpr int RUN_TOKENS = 32;               // tokens per expert run in prompt blocks
constexpr int TC_FLOOR = 17;                 // use tensor cores from 17 rows up (decode <= 16 always stays on fast dec kernels)
constexpr int EOS = 2, THINK = 34, END_THINK = 35;
constexpr size_t GDP_S = size_t(GH) * GV * GK, GDP_H = size_t(3) * QKV;  // recurrent state and conv history
constexpr size_t GDP_LAYER = GDP_S + GDP_H;                               // floats of one GDP layer
constexpr size_t LANE_STATE = GDP_LAYER * GDP_LAYERS;                     // floats of a conversation's state

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
inline void blas_check(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS " + std::to_string(int(e)));
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
__device__ __forceinline__ float half_at(const uint8_t* p) {
    __half_raw r; r.x = uint16_t(p[0] | p[1] << 8); return __half2float(__half(r));
}
__device__ __forceinline__ float warp_sum(float x) { for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(~0u, x, d); return x; }
__device__ __forceinline__ float warp_max(float x) { for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_xor_sync(~0u, x, d)); return x; }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float relu2c(float z) { const float t = fmaxf(16.f * tanhf(z / 16.f), 0.f); return t * t; }
__device__ __forceinline__ int dot16(int4 a, int4 b) {
    int s = __dp4a(a.x, b.x, 0); s = __dp4a(a.y, b.y, s); s = __dp4a(a.z, b.z, s); return __dp4a(a.w, b.w, s);
}
// Turing integer tensor core: D[8 rows][8 tokens] += A[8][16] * B[16][8].
__device__ __forceinline__ void mma8(int& d0, int& d1, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
}
// Sum (or max) over the block; blockDim a multiple of 32, at most 1024. Every thread gets the result.
template <bool MAX = false> __device__ float block_reduce(float x) {
    __shared__ float s[32];
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    x = MAX ? warp_max(x) : warp_sum(x);
    __syncthreads();
    if (!l) s[w] = x;
    __syncthreads();
    const float id = MAX ? -INFINITY : 0.f;
    x = threadIdx.x < blockDim.x / 32 ? s[threadIdx.x] : id;
    if (!w) x = MAX ? warp_max(x) : warp_sum(x);
    if (!threadIdx.x) s[0] = x;
    __syncthreads();
    return s[0];
}
__device__ __forceinline__ float block_sum(float x) { return block_reduce<false>(x); }
__device__ __forceinline__ float block_max(float x) { return block_reduce<true>(x); }

// A device buffer that frees itself.
struct Buffer {
    void* p = nullptr; size_t bytes = 0;
    Buffer() = default;
    explicit Buffer(size_t n) { allocate(n); }
    void allocate(size_t n) { release(); if (n) check(cudaMalloc(&p, n), "device buffer"); bytes = n; }
    void release() { if (p) cudaFree(p); p = nullptr; bytes = 0; }
    ~Buffer() { release(); }
    Buffer(const Buffer&) = delete; Buffer& operator=(const Buffer&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};
// Page-locked host memory.
struct Pinned {
    void* p = nullptr; size_t bytes = 0;
    void allocate(size_t n) { release(); check(cudaMallocHost(&p, n), "pinned host memory"); bytes = n; }
    void release() { if (p) cudaFreeHost(p); p = nullptr; bytes = 0; }
    ~Pinned() { release(); }
    Pinned() = default; Pinned(const Pinned&) = delete;
    Pinned(Pinned&& o) noexcept : p(o.p), bytes(o.bytes) { o.p = nullptr; o.bytes = 0; }
    template <class T> T* as() const { return static_cast<T*>(p); }
};
// Page-locked host memory mapped into the GPU address space for zero-copy KV reads/writes.
struct MappedPinned {
    void* host = nullptr; void* dev = nullptr; size_t bytes = 0;
    void allocate(size_t n) {
        release();
        if (!n) return;
        check(cudaHostAlloc(&host, n, cudaHostAllocMapped), "mapped host memory");
        check(cudaHostGetDevicePointer(&dev, host, 0), "mapped host device pointer");
        bytes = n;
    }
    void release() { if (host) cudaFreeHost(host); host = dev = nullptr; bytes = 0; }
    ~MappedPinned() { release(); }
    MappedPinned() = default; MappedPinned(const MappedPinned&) = delete;
    template <class T> T* as_host() const { return static_cast<T*>(host); }
    template <class T> T* as_dev() const { return static_cast<T*>(dev); }
};
}  // namespace nc
