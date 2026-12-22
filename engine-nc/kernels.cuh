#pragma once
// Fast SM75 kernels of bjn-nc.
// Every value a row gets depends only on that row (and its conversation's state and context), never on the other rows
// of the launch.
//
// Formats on the card (zero extra VRAM vs GGUF):
//  - Q8 matrices: int8 codes [n][k] + FP16 scales [n][k/32]. Decode: coalesced dp4a; Prompt: INT8 Tensor Cores (mma8).
//  - FP16 matrices (converted from BF16 at load, max|w| <= 1.6): __half [n][k]. Decode: half2; Prompt: cuBLAS FP16 TC.
//  - IQ3_S experts (repacked SoA per expert, exact 110 B/block): Decode: coalesced dp4a + branchless signs;
//    Prompt: INT8 Tensor Cores (mma8), with e1 fusing ReLU^2 + Q8 quantization directly into qh_codes/qh_scales.
//  - LM head (output.weight Q8 split into 4-bit high/low nibble planes, exact 816 MiB): exact-bound prepass reads
//    only the high nibbles (~half the traffic), then evaluates exact Q8 only on surviving rows.
#include "common.cuh"
#include "iq3s_grid.cuh"
#include <mma.h>

namespace nc {

enum Kind : int { KQ8 = 0, KF16 = 1, KIQ3 = 2 };
struct Mat { const uint8_t* codes = nullptr; const __half* scales = nullptr; int k = 0, n = 0, kind = 0; size_t expert = 0; };
// Split-nibble Q8 head: hi holds signed high nibbles, lo unsigned low nibbles (each uint2 per 16 weights).
struct HeadMat { const uint2* hi = nullptr; const uint2* lo = nullptr; const __half* scales = nullptr; int k = 0, n = 0; };
// Q8 image of activation rows: codes [row][cp], scales [row][sp], one scale per 32 values.
struct Q8 { int8_t* codes; float* scales; size_t cp, sp; };

// Where the rows of a launch belong. A request's rows are consecutive and in position order.
struct Req {
    int first, rows, pos;     // its rows in the launch, position of the first
    float* state;             // GDP state of its conversation: per GDP layer S [24][64][128] then history [3][16896]
    float* bank;              // GDP S after each of its rows but the last (for speculative rollback)
    const int* pages;         // index pages of its conversation (always in VRAM; also host-KV backing slot)
    const int* kv_pages;      // VRAM KV slot per logical page (>= 0), or -1 when KV lives in mapped host RAM
};
struct RowInfo { int req, pos; };

// ---- Activations & norms
__global__ void quantize_rows(const float* __restrict__ x, size_t xp, int k, Q8 q) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b * 32 >= k) return;
    const float v = x[size_t(r) * xp + b * 32 + lane];
    const float s = warp_max(fabsf(v)) / 127.f;
    const int c = s > 0.f ? __float2int_rn(v / s) : 0;
    q.codes[size_t(r) * q.cp + b * 32 + lane] = int8_t(max(-127, min(127, c)));
    if (!lane) q.scales[size_t(r) * q.sp + b] = s;
}
__global__ void relu2_quantize_rows(const float* __restrict__ x, size_t xp, int k, Q8 q) {
    const int r = blockIdx.y, b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b * 32 >= k) return;
    const float v = relu2c(x[size_t(r) * xp + b * 32 + lane]);
    const float s = warp_max(v) / 127.f;
    const int c = s > 0.f ? __float2int_rn(v / s) : 0;
    q.codes[size_t(r) * q.cp + b * 32 + lane] = int8_t(max(-127, min(127, c)));
    if (!lane) q.scales[size_t(r) * q.sp + b] = s;
}
__global__ void to_fp16(const float* __restrict__ x, size_t xp, int k, __half* __restrict__ y, size_t yp) {
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < k) y[size_t(r) * yp + i] = __float2half_rn(x[size_t(r) * xp + i]);
}
__global__ void relu2_to_fp16(const float* __restrict__ x, size_t xp, int k, __half* __restrict__ y, size_t yp) {
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < k) y[size_t(r) * yp + i] = __float2half_rn(relu2c(x[size_t(r) * xp + i]));
}
// Vectorized Q8 -> FP16 dequant for cuBLAS FP16 Tensor Core prompt blocks: 1 thread = 16 weights (half a 32-block).
// grid (ceil(total_16 / 256)), 256 threads.
__global__ void dequant_q8_f16(Mat m, __half* __restrict__ out) {
    const size_t tile = size_t(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = size_t(m.n) * (m.k / 16);
    if (tile >= total) return;
    const int4 c = __ldg(reinterpret_cast<const int4*>(m.codes) + tile);
    const float s = __half2float(__ldg(m.scales + (tile >> 1)));
    const uint32_t w[4] = {uint32_t(c.x), uint32_t(c.y), uint32_t(c.z), uint32_t(c.w)};
    __half2 h[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = w[j];
        h[2 * j] = __floats2half2_rn(float(int8_t(u)) * s, float(int8_t(u >> 8)) * s);
        h[2 * j + 1] = __floats2half2_rn(float(int8_t(u >> 16)) * s, float(int8_t(u >> 24)) * s);
    }
    uint4* dst = reinterpret_cast<uint4*>(out) + tile * 2;
    dst[0] = *reinterpret_cast<const uint4*>(h);
    dst[1] = *reinterpret_cast<const uint4*>(h + 4);
}
__global__ void copy_iq3s_grid(uint32_t* out) { out[threadIdx.x] = iq3s_grid[threadIdx.x]; }
// out = RMS(sum_s a_s R_s) * w (eps 1e-5); optionally also writes Q8 image. grid (rows), 1024 threads.
__global__ void read_norm(const float* __restrict__ R, float a0, float a1, float a2, const float* __restrict__ w,
                          float* __restrict__ out, size_t op, Q8 q, bool write_q8) {
    const float* row = R + size_t(blockIdx.x) * 3 * D;
    float v[3], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        v[j] = fmaf(a2, row[2 * D + i], fmaf(a1, row[D + i], a0 * row[i]));
        ss = fmaf(v[j], v[j], ss);
    }
    const float inv = w ? rsqrtf(block_sum(ss) / D + 1e-5f) : 1.f;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        const float y = w ? v[j] * inv * w[i] : v[j];
        if (out) out[size_t(blockIdx.x) * op + i] = y;
        if (write_q8) {
            const float s = warp_max(fabsf(y)) / 127.f;
            const int c = s > 0.f ? __float2int_rn(y / s) : 0;
            q.codes[size_t(blockIdx.x) * q.cp + i] = int8_t(max(-127, min(127, c)));
            if (!lane) q.scales[size_t(blockIdx.x) * q.sp + i / 32] = s;
        }
    }
}
// R_s = keep_s * R_s + write_s * u. grid (D/256, rows).
__global__ void write_streams(float* __restrict__ R, const float* __restrict__ u, size_t up, float k0, float k1, float k2,
                              float w0, float w1, float w2) {
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    float* row = R + size_t(r) * 3 * D;
    const float x = u[size_t(r) * up + i];
    row[i] = fmaf(w0, x, k0 * row[i]);
    row[D + i] = fmaf(w1, x, k1 * row[D + i]);
    row[2 * D + i] = fmaf(w2, x, k2 * row[2 * D + i]);
}
// Fused write_streams + optional Rpre copy + read_norm + optional Q8 quantize: saves 72 launches and R round-trips per step.
// grid (rows), 1024 threads.
__global__ void write_and_read_norm(float* __restrict__ R, float* __restrict__ Rpre, const float* __restrict__ u,
                                    float k0, float k1, float k2, float w0, float w1, float w2,
                                    float a0, float a1, float a2, const float* __restrict__ nw,
                                    float* __restrict__ out, Q8 q, bool write_q8) {
    float* row = R + size_t(blockIdx.x) * 3 * D;
    float* pre = Rpre ? Rpre + size_t(blockIdx.x) * 3 * D : nullptr;
    const float* ur = u + size_t(blockIdx.x) * D;
    float v[3], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        const float ux = ur[i];
        const float r0 = fmaf(w0, ux, k0 * row[i]);
        const float r1 = fmaf(w1, ux, k1 * row[D + i]);
        const float r2 = fmaf(w2, ux, k2 * row[2 * D + i]);
        row[i] = r0; row[D + i] = r1; row[2 * D + i] = r2;
        if (pre) { pre[i] = r0; pre[D + i] = r1; pre[2 * D + i] = r2; }
        v[j] = fmaf(a2, r2, fmaf(a1, r1, a0 * r0));
        ss = fmaf(v[j], v[j], ss);
    }
    const float inv = nw ? rsqrtf(block_sum(ss) / D + 1e-5f) : 1.f;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = threadIdx.x + j * 1024;
        const float y = nw ? v[j] * inv * nw[i] : v[j];
        out[size_t(blockIdx.x) * D + i] = y;
        if (write_q8) {
            const float s = warp_max(fabsf(y)) / 127.f;
            const int c = s > 0.f ? __float2int_rn(y / s) : 0;
            q.codes[size_t(blockIdx.x) * q.cp + i] = int8_t(max(-127, min(127, c)));
            if (!lane) q.scales[size_t(blockIdx.x) * q.sp + i / 32] = s;
        }
    }
}
__global__ void rms_rows(const float* __restrict__ x, size_t xp, const float* __restrict__ w, int n, float* __restrict__ y, size_t yp) {
    const float* row = x + size_t(blockIdx.x) * xp;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(row[i], row[i], ss);
    const float inv = rsqrtf(block_sum(ss) / n + 1e-5f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[size_t(blockIdx.x) * yp + i] = row[i] * inv * w[i];
}
__global__ void layer_norm_rows(const float* __restrict__ x, size_t xp, const float* __restrict__ w, const float* __restrict__ b,
                                int n, float* __restrict__ y, size_t yp) {
    const float* row = x + size_t(blockIdx.x) * xp;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += row[i];
    const float mean = block_sum(s) / n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float c = row[i] - mean; ss = fmaf(c, c, ss); }
    const float inv = rsqrtf(block_sum(ss) / n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[size_t(blockIdx.x) * yp + i] = (row[i] - mean) * inv * w[i] + b[i];
}
__global__ void add_rows(float* __restrict__ y, size_t yp, const float* __restrict__ x, size_t xp, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[size_t(blockIdx.y) * yp + i] += x[size_t(blockIdx.y) * xp + i];
}
__global__ void embed_streams(const float* __restrict__ e, float* __restrict__ R) {
    const int r = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    const float v = e[size_t(r) * D + i];
    float* row = R + size_t(r) * 3 * D;
    row[i] = v; row[D + i] = v; row[2 * D + i] = v;
}

// ---- Q8 projections (decode: coalesced 16B/lane dp4a; prompt: INT8 Tensor Cores m8n8k16)
template <int R> __global__ void __launch_bounds__(128) project_q8_dec(Mat m, Q8 x, int rows, float* __restrict__ y, size_t yp) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= m.n) return;
    const int tiles = m.k / 16;
    const int4* wc = reinterpret_cast<const int4*>(m.codes) + size_t(n) * tiles;
    const __half* ws = m.scales + size_t(n) * (m.k / 32);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const int4 w = __ldg(wc + i);
        const float f = __half2float(__ldg(ws + (i >> 1)));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const int4 xa = reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp)[i];
                acc[r] = fmaf(float(dot16(w, xa)), f * x.scales[size_t(r) * x.sp + (i >> 1)], acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + n] = s;
        }
    }
}
// Fused GDP Q+K+V+Z (all Q8, k=D, writing to contiguous slices of P). grid (ceil((n0+n1+n2+n3)/4)), 128 threads.
template <int R> __global__ void __launch_bounds__(128) project_q8_quad(Mat m0, Mat m1, Mat m2, Mat m3, Q8 x, int rows,
                                                                        float* __restrict__ y, size_t yp) {
    int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int out_col = col;
    Mat m = m0;
    if (col >= m.n) { col -= m.n; m = m1; }
    if (col >= m.n) { col -= m.n; m = m2; }
    if (col >= m.n) { col -= m.n; m = m3; }
    if (col >= m.n) return;
    const int tiles = m.k / 16;
    const int4* wc = reinterpret_cast<const int4*>(m.codes) + size_t(col) * tiles;
    const __half* ws = m.scales + size_t(col) * (m.k / 32);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const int4 w = __ldg(wc + i);
        const float f = __half2float(__ldg(ws + (i >> 1)));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const int4 xa = reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp)[i];
                acc[r] = fmaf(float(dot16(w, xa)), f * x.scales[size_t(r) * x.sp + (i >> 1)], acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + out_col] = s;
        }
    }
}
// Shared-memory tiled Q8 projection for multi-user decode (rows 5..16): tiles x into 6 KB shared mem per 512-el k-chunk
// so weights are read once, L1 never thrashes on x, and register count stays ~56 (vs 128 spilling before). Bit-exact with project_q8_dec.
template <int R> __global__ void __launch_bounds__(128, 4) project_q8_dec_sh(Mat m, Q8 x, int rows, float* __restrict__ y, size_t yp) {
    __shared__ int4 sh_x[R][32];
    __shared__ float sh_xs[R][16];
    const int t = threadIdx.x, lane = t & 31, n = blockIdx.x * 4 + (t >> 5);
    const int tiles = m.k / 16;
    const bool valid = n < m.n;
    const int4* wc = reinterpret_cast<const int4*>(m.codes) + size_t(valid ? n : 0) * tiles;
    const __half* ws = m.scales + size_t(valid ? n : 0) * (m.k / 32);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int c = 0; c < tiles; c += 32) {
        for (int idx = t; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, j = idx & 31;
            sh_x[r][j] = __ldg(reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp) + c + j);
        }
        for (int idx = t; idx < rows * 16; idx += 128) {
            const int r = idx >> 4, j = idx & 15;
            sh_xs[r][j] = __ldg(x.scales + size_t(r) * x.sp + (c >> 1) + j);
        }
        __syncthreads();
        if (valid) {
            const int i = c + lane;
            const int4 w = __ldg(wc + i);
            const float f = __half2float(__ldg(ws + (i >> 1)));
            const int sb = lane >> 1;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) acc[r] = fmaf(float(dot16(w, sh_x[r][lane])), f * sh_xs[r][sb], acc[r]);
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + n] = s;
        }
    }
}
template <int R> __global__ void __launch_bounds__(128, 4) project_q8_quad_sh(Mat m0, Mat m1, Mat m2, Mat m3, Q8 x, int rows,
                                                                              float* __restrict__ y, size_t yp) {
    __shared__ int4 sh_x[R][32];
    __shared__ float sh_xs[R][16];
    const int t = threadIdx.x, lane = t & 31;
    int col = blockIdx.x * 4 + (t >> 5);
    const int out_col = col;
    Mat m = m0;
    if (col >= m.n) { col -= m.n; m = m1; }
    if (col >= m.n) { col -= m.n; m = m2; }
    if (col >= m.n) { col -= m.n; m = m3; }
    const bool valid = col < m.n;
    const int tiles = m0.k / 16;
    const int4* wc = reinterpret_cast<const int4*>(m.codes) + size_t(valid ? col : 0) * tiles;
    const __half* ws = m.scales + size_t(valid ? col : 0) * (m0.k / 32);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int c = 0; c < tiles; c += 32) {
        for (int idx = t; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, j = idx & 31;
            sh_x[r][j] = __ldg(reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp) + c + j);
        }
        for (int idx = t; idx < rows * 16; idx += 128) {
            const int r = idx >> 4, j = idx & 15;
            sh_xs[r][j] = __ldg(x.scales + size_t(r) * x.sp + (c >> 1) + j);
        }
        __syncthreads();
        if (valid) {
            const int i = c + lane;
            const int4 w = __ldg(wc + i);
            const float f = __half2float(__ldg(ws + (i >> 1)));
            const int sb = lane >> 1;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) acc[r] = fmaf(float(dot16(w, sh_x[r][lane])), f * sh_xs[r][sb], acc[r]);
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + out_col] = s;
        }
    }
}
// Turing INT8 Tensor Core Q8 GEMM. TALL=true: 128 rows x 8*NT tokens per CTA; TALL=false: 64 rows x 16*NT tokens.
constexpr int STAGED_STRIDE = 272;
template <int NT, bool TALL = true>
__global__ void __launch_bounds__(256) prompt_q8_tc(Mat m, Q8 x, int rows, float* __restrict__ y, size_t yp) {
    constexpr int tile = TALL ? 8 * NT : 16 * NT;
    __shared__ alignas(16) int8_t codes[tile * STAGED_STRIDE];
    __shared__ float scales[tile * 8];
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31, g = lane >> 2, quad = lane & 3;
    const int first = blockIdx.y * tile, half = TALL ? 0 : (warp & 1) * 8 * NT;
    const int base = TALL ? blockIdx.x * 128 + warp * 16 : blockIdx.x * 64 + (warp >> 1) * 16;
    const bool active = base < m.n && first + half < rows;
    const int r0 = base + g, r1 = r0 + 8;
    const bool v0 = r0 < m.n, v1 = r1 < m.n;
    const int blocks = m.k / 32;
    const auto* w0 = reinterpret_cast<const unsigned*>(m.codes + size_t(v0 ? r0 : 0) * m.k) + quad;
    const auto* w1 = reinterpret_cast<const unsigned*>(m.codes + size_t(v1 ? r1 : 0) * m.k) + quad;
    const auto* s0 = m.scales + size_t(v0 ? r0 : 0) * blocks;
    const auto* s1 = m.scales + size_t(v1 ? r1 : 0) * blocks;
    float sum[NT][4] = {};
    for (int chunk = 0; chunk < m.k / 256; ++chunk) {
        for (int i = thread; i < tile * 16; i += 256) {
            const int slot = i >> 4, token = first + slot;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (token < rows) v = reinterpret_cast<const uint4*>(x.codes + size_t(token) * x.cp)[chunk * 16 + (i & 15)];
            *reinterpret_cast<uint4*>(codes + slot * STAGED_STRIDE + (i & 15) * 16) = v;
        }
        for (int i = thread; i < tile * 8; i += 256) {
            const int token = first + (i >> 3);
            scales[i] = token < rows ? x.scales[size_t(token) * x.sp + chunk * 8 + (i & 7)] : 0.f;
        }
        __syncthreads();
        if (active) {
            for (int b = 0; b < 8; ++b) {
                int acc[NT][4] = {};
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int word = chunk * 64 + b * 8 + s * 4;
                    const unsigned a0 = __ldg(w0 + word), a1 = __ldg(w1 + word);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const unsigned xv = *reinterpret_cast<const unsigned*>(
                            codes + (half + t * 8 + g) * STAGED_STRIDE + b * 32 + s * 16 + quad * 4);
                        mma8(acc[t][0], acc[t][1], a0, xv);
                        mma8(acc[t][2], acc[t][3], a1, xv);
                    }
                }
                const float f0 = __half2float(__ldg(s0 + chunk * 8 + b)), f1 = __half2float(__ldg(s1 + chunk * 8 + b));
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int slot = half + t * 8 + quad * 2;
                    const float x0 = scales[slot * 8 + b], x1 = scales[(slot + 1) * 8 + b];
                    sum[t][0] = fmaf(float(acc[t][0]), f0 * x0, sum[t][0]);
                    sum[t][1] = fmaf(float(acc[t][1]), f0 * x1, sum[t][1]);
                    sum[t][2] = fmaf(float(acc[t][2]), f1 * x0, sum[t][2]);
                    sum[t][3] = fmaf(float(acc[t][3]), f1 * x1, sum[t][3]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int token = first + half + t * 8 + quad * 2 + c;
            if (token >= rows) continue;
            float* out = y + size_t(token) * yp;
            if (v0) out[r0] = sum[t][c];
            if (v1) out[r1] = sum[t][2 + c];
        }
    }
}

// ---- FP16 projections (decode: coalesced half2; small-n fused variants; prompt uses cuBLAS FP16 TC)
__device__ __forceinline__ float dot8_f16(uint4 w, const float4* xr) {
    const __half2* wh = reinterpret_cast<const __half2*>(&w);
    const float2 a0 = __half22float2(wh[0]), a1 = __half22float2(wh[1]);
    const float2 a2 = __half22float2(wh[2]), a3 = __half22float2(wh[3]);
    const float4 v0 = xr[0], v1 = xr[1];
    float s = a0.x * v0.x;
    s = fmaf(a0.y, v0.y, s); s = fmaf(a1.x, v0.z, s); s = fmaf(a1.y, v0.w, s);
    s = fmaf(a2.x, v1.x, s); s = fmaf(a2.y, v1.y, s); s = fmaf(a3.x, v1.z, s);
    return fmaf(a3.y, v1.w, s);
}
template <int R> __global__ void __launch_bounds__(128) project_f16_dec(Mat m, const float* __restrict__ x, size_t xp, int rows,
                                                                        float* __restrict__ y, size_t yp) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (n >= m.n) return;
    const int tiles = m.k / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(m.codes) + size_t(n) * tiles;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const uint4 w = __ldg(wr + i);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) acc[r] += dot8_f16(w, reinterpret_cast<const float4*>(x + size_t(r) * xp + i * 8));
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + n] = s;
        }
    }
}
// Fused GDP decay (24) + beta (72) = 96 rows: 1 CTA (128 threads) per row so all 72 SMs stay busy.
template <int R> __global__ void __launch_bounds__(128) project_f16_ab(Mat m0, Mat m1, const float* __restrict__ x, size_t xp,
                                                                       int rows, float* __restrict__ y, size_t yp) {
    __shared__ float part[R][4];
    int col = blockIdx.x;
    const int out_col = col;
    Mat m = m0;
    if (col >= m.n) { col -= m.n; m = m1; }
    if (col >= m.n) return;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, tiles = m.k / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(m.codes) + size_t(col) * tiles;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = t; i < tiles; i += 128) {
        const uint4 w = __ldg(wr + i);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) acc[r] += dot8_f16(w, reinterpret_cast<const float4*>(x + size_t(r) * xp + i * 8));
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) part[r][warp] = s;
        }
    }
    __syncthreads();
    if (!t) {
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) y[size_t(r) * yp + out_col] = (part[r][0] + part[r][1]) + (part[r][2] + part[r][3]);
    }
}
// Fused DSA K (256) + V (256) + IK (128) + IW (4) = 644 rows into KVI.
template <int R> __global__ void __launch_bounds__(128) project_f16_kvi(Mat m0, Mat m1, Mat m2, Mat m3, const float* __restrict__ x,
                                                                        size_t xp, int rows, float* __restrict__ y, size_t yp) {
    int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, out_col = col;
    Mat m = m0;
    if (col >= m.n) { col -= m.n; m = m1; }
    if (col >= m.n) { col -= m.n; m = m2; }
    if (col >= m.n) { col -= m.n; m = m3; }
    if (col >= m.n) return;
    const int tiles = m.k / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(m.codes) + size_t(col) * tiles;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const uint4 w = __ldg(wr + i);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            if (r < rows) acc[r] += dot8_f16(w, reinterpret_cast<const float4*>(x + size_t(r) * xp + i * 8));
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + out_col] = s;
        }
    }
}

// Shared-memory tiled FP16 decode projections for multi-user decode (rows 5..16): avoids 144 KB float x L1 thrashing.
template <int R> __global__ void __launch_bounds__(128, 4) project_f16_dec_sh(Mat m, const float* __restrict__ x, size_t xp, int rows,
                                                                              float* __restrict__ y, size_t yp) {
    __shared__ float4 sh_x[R][64];
    const int t = threadIdx.x, lane = t & 31, n = blockIdx.x * 4 + (t >> 5);
    const int tiles = m.k / 8;
    const bool valid = n < m.n;
    const uint4* wr = reinterpret_cast<const uint4*>(m.codes) + size_t(valid ? n : 0) * tiles;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int c = 0; c < tiles; c += 32) {
        for (int idx = t; idx < rows * 64; idx += 128) {
            const int r = idx >> 6, j = idx & 63;
            sh_x[r][j] = __ldg(reinterpret_cast<const float4*>(x + size_t(r) * xp) + c * 2 + j);
        }
        __syncthreads();
        if (valid) {
            const uint4 w = __ldg(wr + c + lane);
            #pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < rows) acc[r] += dot8_f16(w, &sh_x[r][lane * 2]);
        }
        __syncthreads();
    }
    if (!valid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + n] = s;
        }
    }
}
template <int R> __global__ void __launch_bounds__(128, 4) project_f16_kvi_sh(Mat m0, Mat m1, Mat m2, Mat m3, const float* __restrict__ x,
                                                                              size_t xp, int rows, float* __restrict__ y, size_t yp) {
    __shared__ float4 sh_x[R][64];
    const int t = threadIdx.x, lane = t & 31;
    int col = blockIdx.x * 4 + (t >> 5), out_col = col;
    Mat m = m0;
    if (col >= m.n) { col -= m.n; m = m1; }
    if (col >= m.n) { col -= m.n; m = m2; }
    if (col >= m.n) { col -= m.n; m = m3; }
    const bool valid = col < m.n;
    const int tiles = m0.k / 8;
    const uint4* wr = reinterpret_cast<const uint4*>(m.codes) + size_t(valid ? col : 0) * tiles;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int c = 0; c < tiles; c += 32) {
        for (int idx = t; idx < rows * 64; idx += 128) {
            const int r = idx >> 6, j = idx & 63;
            sh_x[r][j] = __ldg(reinterpret_cast<const float4*>(x + size_t(r) * xp) + c * 2 + j);
        }
        __syncthreads();
        if (valid) {
            const uint4 w = __ldg(wr + c + lane);
            #pragma unroll
            for (int r = 0; r < R; ++r)
                if (r < rows) acc[r] += dot8_f16(w, &sh_x[r][lane * 2]);
        }
        __syncthreads();
    }
    if (!valid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) y[size_t(r) * yp + out_col] = s;
        }
    }
}

// ---- Routed experts (repacked IQ3_S SoA per expert: qs[64*M], signs[32*M], qh[8*M], scales[4*M], d[2*M]).
// Branchless negation of 4 positive odd bytes (1..15) using 4 sign bits: (v ^ 0xff) + 1 never carries across bytes.
__device__ __forceinline__ int iq3s_sign4(uint32_t g, uint32_t s) {
    const uint32_t m = __vcmpne4((s * 0x01010101u) & 0x08040201u, 0u);
    return int(__vsub4(g ^ m, m));
}
// Small-batch expert plan (decode / short prompt tail: up to TC_FLOOR rows).
constexpr int DEC_USES = 4;
struct ExpertPlan { int count; int expert[TC_FLOOR * TOP]; int uses[TC_FLOOR * TOP]; int pair[TC_FLOOR * TOP][DEC_USES]; };
__global__ void __launch_bounds__(N_EXPERT) plan_experts(const int* __restrict__ ids, int pairs, ExpertPlan* plan) {
    __shared__ short chosen[TC_FLOOR * TOP];
    if (!threadIdx.x) plan->count = 0;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) chosen[i] = short(ids[i]);
    __syncthreads();
    const int e = threadIdx.x;
    int slot = -1, used = 0;
    for (int p = 0; p < pairs; ++p) {
        if (chosen[p] != e) continue;
        if (!used) { slot = atomicAdd(&plan->count, 1); plan->expert[slot] = e; }
        plan->pair[slot][used++] = p;
        if (used == DEC_USES) { plan->uses[slot] = used; used = 0; }
    }
    if (used) plan->uses[slot] = used;
}
// Unified IQ3_S decode kernel: FIRST=true (ITERS=2 -> 32 rows/CTA = 1 exact Q8 block!) fuses ReLU^2 + Q8 quantization
// directly into out_q (zero eh buffer roundtrip, removes 28 relu2_quantize_rows launches per step!); FIRST=false (ITERS=1) writes y.
// 4 rows/warp x 8 groups/row = 32 lanes reading block-major [B, n] 100% contiguously (256B qs, 128B signs per warp),
// with 32-bank __shared__ grid[512] (1.5x faster than L1 __ldg on real random codebook indices).
// grid (m.n / (16 * ITERS), max_entries), 128 threads.
template <bool FIRST, int R, int ITERS>
__global__ void __launch_bounds__(128) expert_iq3_dec(Mat m, const ExpertPlan* __restrict__ plan, Q8 x, Q8 out_q,
                                                      float* __restrict__ y, size_t yp) {
    __shared__ uint32_t sgrid[512];
    __shared__ float qbuf[R][32];
    const int entry = blockIdx.y;
    if (entry >= plan->count) return;
    for (int i = threadIdx.x; i < 512; i += 128) sgrid[i] = iq3s_grid[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r_in_w = lane >> 3, sub = lane & 7;
    const int uses = plan->uses[entry], B = m.k / 256;
    const size_t M = size_t(m.n) * B;
    const uint8_t* base = m.codes + size_t(plan->expert[entry]) * m.expert;
    const uint2* qs = reinterpret_cast<const uint2*>(base);
    const uint32_t* signs = reinterpret_cast<const uint32_t*>(base + M * 64);
    const uint8_t* qh = base + M * 96;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(base + M * 104);
    const __half* ds = reinterpret_cast<const __half*>(base + M * 108);
    if (uses == 1) {
        const int p0 = plan->pair[entry][0], in0 = FIRST ? p0 / TOP : p0;
        const int4* x0 = reinterpret_cast<const int4*>(x.codes + size_t(in0) * x.cp);
        const float* xs0 = x.scales + size_t(in0) * x.sp;
        #pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int n = (blockIdx.x * ITERS + it) * 16 + warp * 4 + r_in_w;
            if (n >= m.n) break;
            float a0 = 0.f;
            for (int b = 0; b < B; ++b) {
                const size_t blk = size_t(b) * m.n + n, gid = blk * 8 + sub;
                const uint2 q8 = __ldg(qs + gid);
                const uint32_t sg = __ldg(signs + gid), h = __ldg(qh + gid);
                const float db = __half2float(__ldg(ds + blk)) * float(1 + 2 * ((__ldg(sc + blk) >> (4 * sub)) & 15));
                const int g = b * 8 + sub;
                const int4 v0 = x0[g * 2], v1 = x0[g * 2 + 1];
                int d = __dp4a(iq3s_sign4(sgrid[(q8.x & 255u) | ((h & 1u) << 8)], sg & 15u), v0.x, 0);
                d = __dp4a(iq3s_sign4(sgrid[((q8.x >> 8) & 255u) | (((h >> 1) & 1u) << 8)], (sg >> 4) & 15u), v0.y, d);
                d = __dp4a(iq3s_sign4(sgrid[((q8.x >> 16) & 255u) | (((h >> 2) & 1u) << 8)], (sg >> 8) & 15u), v0.z, d);
                d = __dp4a(iq3s_sign4(sgrid[(q8.x >> 24) | (((h >> 3) & 1u) << 8)], (sg >> 12) & 15u), v0.w, d);
                d = __dp4a(iq3s_sign4(sgrid[(q8.y & 255u) | (((h >> 4) & 1u) << 8)], (sg >> 16) & 15u), v1.x, d);
                d = __dp4a(iq3s_sign4(sgrid[((q8.y >> 8) & 255u) | (((h >> 5) & 1u) << 8)], (sg >> 20) & 15u), v1.y, d);
                d = __dp4a(iq3s_sign4(sgrid[((q8.y >> 16) & 255u) | (((h >> 6) & 1u) << 8)], (sg >> 24) & 15u), v1.z, d);
                d = __dp4a(iq3s_sign4(sgrid[(q8.y >> 24) | (((h >> 7) & 1u) << 8)], sg >> 28), v1.w, d);
                a0 = fmaf(float(d), db * xs0[g], a0);
            }
            a0 += __shfl_xor_sync(~0u, a0, 1); a0 += __shfl_xor_sync(~0u, a0, 2); a0 += __shfl_xor_sync(~0u, a0, 4);
            if (!sub) {
                if constexpr (FIRST) qbuf[0][it * 16 + warp * 4 + r_in_w] = relu2c(a0);
                else y[size_t(p0) * yp + n] = a0;
            }
        }
        if constexpr (FIRST) {
            __syncthreads();
            if (!warp) {
                const float v = qbuf[0][lane];
                const float s = warp_max(v) / 127.f;
                const int c = s > 0.f ? __float2int_rn(v / s) : 0;
                out_q.codes[size_t(p0) * out_q.cp + blockIdx.x * 32 + lane] = int8_t(max(-127, min(127, c)));
                if (!lane) out_q.scales[size_t(p0) * out_q.sp + blockIdx.x] = s;
            }
        }
        return;
    }
    int in_id[R], out_id[R];
    #pragma unroll
    for (int u = 0; u < R; ++u) {
        const int p = u < uses ? plan->pair[entry][u] : 0;
        in_id[u] = FIRST ? p / TOP : p; out_id[u] = p;
    }
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int n = (blockIdx.x * ITERS + it) * 16 + warp * 4 + r_in_w;
        if (n >= m.n) break;
        float acc[R] = {};
        for (int b = 0; b < B; ++b) {
            const size_t blk = size_t(b) * m.n + n, gid = blk * 8 + sub;
            const uint2 q8 = __ldg(qs + gid);
            const uint32_t sg = __ldg(signs + gid), h = __ldg(qh + gid);
            const float db = __half2float(__ldg(ds + blk)) * float(1 + 2 * ((__ldg(sc + blk) >> (4 * sub)) & 15));
            int w[8];
            w[0] = iq3s_sign4(sgrid[(q8.x & 255u) | ((h & 1u) << 8)], sg & 15u);
            w[1] = iq3s_sign4(sgrid[((q8.x >> 8) & 255u) | (((h >> 1) & 1u) << 8)], (sg >> 4) & 15u);
            w[2] = iq3s_sign4(sgrid[((q8.x >> 16) & 255u) | (((h >> 2) & 1u) << 8)], (sg >> 8) & 15u);
            w[3] = iq3s_sign4(sgrid[(q8.x >> 24) | (((h >> 3) & 1u) << 8)], (sg >> 12) & 15u);
            w[4] = iq3s_sign4(sgrid[(q8.y & 255u) | (((h >> 4) & 1u) << 8)], (sg >> 16) & 15u);
            w[5] = iq3s_sign4(sgrid[((q8.y >> 8) & 255u) | (((h >> 5) & 1u) << 8)], (sg >> 20) & 15u);
            w[6] = iq3s_sign4(sgrid[((q8.y >> 16) & 255u) | (((h >> 6) & 1u) << 8)], (sg >> 24) & 15u);
            w[7] = iq3s_sign4(sgrid[(q8.y >> 24) | (((h >> 7) & 1u) << 8)], sg >> 28);
            const int g = b * 8 + sub;
            #pragma unroll
            for (int u = 0; u < R; ++u) {
                if (u < uses) {
                    const int4* xa = reinterpret_cast<const int4*>(x.codes + size_t(in_id[u]) * x.cp + g * 32);
                    const int4 v0 = xa[0], v1 = xa[1];
                    int d = __dp4a(w[0], v0.x, 0); d = __dp4a(w[1], v0.y, d); d = __dp4a(w[2], v0.z, d); d = __dp4a(w[3], v0.w, d);
                    d = __dp4a(w[4], v1.x, d); d = __dp4a(w[5], v1.y, d); d = __dp4a(w[6], v1.z, d); d = __dp4a(w[7], v1.w, d);
                    acc[u] = fmaf(float(d), db * x.scales[size_t(in_id[u]) * x.sp + g], acc[u]);
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < R; ++u) {
            if (u < uses) {
                acc[u] += __shfl_xor_sync(~0u, acc[u], 1); acc[u] += __shfl_xor_sync(~0u, acc[u], 2); acc[u] += __shfl_xor_sync(~0u, acc[u], 4);
                if (!sub) {
                    if constexpr (FIRST) qbuf[u][it * 16 + warp * 4 + r_in_w] = relu2c(acc[u]);
                    else y[size_t(out_id[u]) * yp + n] = acc[u];
                }
            }
        }
    }
    if constexpr (FIRST) {
        __syncthreads();
        if (warp < uses) {
            const float v = qbuf[warp][lane];
            const float s = warp_max(v) / 127.f;
            const int c = s > 0.f ? __float2int_rn(v / s) : 0;
            const int p = out_id[warp];
            out_q.codes[size_t(p) * out_q.cp + blockIdx.x * 32 + lane] = int8_t(max(-127, min(127, c)));
            if (!lane) out_q.scales[size_t(p) * out_q.sp + blockIdx.x] = s;
        }
    }
}

// Prompt-block expert runs (up to RUN_TOKENS=32 pairs per run, grouped by expert on 32 CTAs).
constexpr int MAX_RUNS = BLOCK_ROWS * TOP / RUN_TOKENS + N_EXPERT;
struct ExpertRun { int expert, count; int pair[RUN_TOKENS]; };
struct ExpertRuns { int count; ExpertRun run[MAX_RUNS]; };
// grid (32), 256 threads: 16 experts per CTA, 16 threads per expert. out->count must be 0 at launch.
__global__ void __launch_bounds__(256) group_expert_runs(const int* __restrict__ ids, int pairs, ExpertRuns* out) {
    __shared__ short choice[BLOCK_ROWS * TOP];
    __shared__ int counts[16][16], first_run[16], total_uses[16];
    const int thread = threadIdx.x, local = thread >> 4, seg = thread & 15, e = blockIdx.x * 16 + local;
    const int span = (pairs + 15) / 16, begin = min(pairs, seg * span), end = min(pairs, begin + span);
    for (int i = thread; i < pairs; i += 256) choice[i] = short(ids[i]);
    __syncthreads();
    int uses = 0;
    for (int i = begin; i < end; ++i) uses += choice[i] == e;
    counts[local][seg] = uses;
    __syncthreads();
    if (!seg) {
        int all = 0;
        for (int j = 0; j < 16; ++j) all += counts[local][j];
        total_uses[local] = all;
        first_run[local] = all ? atomicAdd(&out->count, (all + RUN_TOKENS - 1) / RUN_TOKENS) : 0;
    }
    __syncthreads();
    if (!uses) return;
    int entry = 0;
    for (int j = 0; j < seg; ++j) entry += counts[local][j];
    const int first = first_run[local], all = total_uses[local];
    for (int i = begin; i < end; ++i) {
        if (choice[i] != e) continue;
        ExpertRun& run = out->run[first + entry / RUN_TOKENS];
        const int slot = entry % RUN_TOKENS;
        if (!slot) { run.expert = e; run.count = min(RUN_TOKENS, all - entry); }
        run.pair[slot] = i;
        ++entry;
    }
}
// Turing INT8 Tensor Core IQ3_S prompt kernel: 128 output rows (8 warps x 16 rows) x 8*TILES tokens per CTA.
// Block-major [B, n] layout keeps all 128 rows contiguous in L1; 16 KB shared memory with 64 KB carveout gives 50% occupancy.
template <bool FIRST, int TILES>
__device__ __forceinline__ void expert_iq3_tc_body(Mat m, const ExpertRun& run, Q8 x, Q8 out_q, float* __restrict__ y, size_t yp,
                                                   int8_t* codes, float* scales, const uint32_t* __restrict__ grid_g, float* stage) {
    const int thread = threadIdx.x, warp = thread >> 5, lane = thread & 31, g = lane >> 2, quad = lane & 3;
    const int base = blockIdx.x * 128 + warp * 16;
    const int r0 = base + g, r1 = r0 + 8;
    const int count = run.count, B = m.k / 256;
    const size_t M = size_t(m.n) * B;
    const uint8_t* exp_base = m.codes + size_t(run.expert) * m.expert;
    const uint8_t* qs = exp_base;
    const uint8_t* signs = exp_base + M * 64;
    const uint8_t* qh = exp_base + M * 96;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(exp_base + M * 104);
    const __half* ds = reinterpret_cast<const __half*>(exp_base + M * 108);
    float sum[TILES][4] = {};
    for (int b = 0; b < B; ++b) {
        for (int i = thread; i < TILES * 128; i += 256) {
            const int slot = i >> 4;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (slot < count) {
                const int p = run.pair[slot], in = FIRST ? p / TOP : p;
                v = reinterpret_cast<const uint4*>(x.codes + size_t(in) * x.cp)[b * 16 + (i & 15)];
            }
            *reinterpret_cast<uint4*>(codes + slot * STAGED_STRIDE + (i & 15) * 16) = v;
        }
        for (int i = thread; i < TILES * 64; i += 256) {
            const int slot = i >> 3;
            float s = 0.f;
            if (slot < count) {
                const int p = run.pair[slot], in = FIRST ? p / TOP : p;
                s = x.scales[size_t(in) * x.sp + b * 8 + (i & 7)];
            }
            scales[i] = s;
        }
        __syncthreads();
        const size_t blk0 = size_t(b) * m.n + r0, blk1 = size_t(b) * m.n + r1;
        const float d0 = __half2float(__ldg(ds + blk0)), d1 = __half2float(__ldg(ds + blk1));
        const uint32_t sc0 = __ldg(sc + blk0), sc1 = __ldg(sc + blk1);
        const uint2* qs0 = reinterpret_cast<const uint2*>(qs + blk0 * 64);
        const uint2* qs1 = reinterpret_cast<const uint2*>(qs + blk1 * 64);
        const uint32_t* sg0 = reinterpret_cast<const uint32_t*>(signs + blk0 * 32);
        const uint32_t* sg1 = reinterpret_cast<const uint32_t*>(signs + blk1 * 32);
        const uint64_t qh0_all = __ldg(reinterpret_cast<const uint64_t*>(qh) + blk0);
        const uint64_t qh1_all = __ldg(reinterpret_cast<const uint64_t*>(qh) + blk1);
        #pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            const float db0 = d0 * float(1 + 2 * ((sc0 >> (4 * grp)) & 15));
            const float db1 = d1 * float(1 + 2 * ((sc1 >> (4 * grp)) & 15));
            const uint2 qv0 = __ldg(qs0 + grp), qv1 = __ldg(qs1 + grp);
            const uint32_t sv0 = __ldg(sg0 + grp), sv1 = __ldg(sg1 + grp);
            const uint32_t h0 = uint32_t(qh0_all >> (8 * grp)), h1 = uint32_t(qh1_all >> (8 * grp));
            int acc[TILES][4] = {};
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint32_t qw0 = s == 0 ? qv0.x : qv0.y;
                const uint32_t qw1 = s == 0 ? qv1.x : qv1.y;
                const int idx = s * 4 + quad;
                const uint32_t q0 = ((qw0 >> (8 * quad)) & 255u) | (((h0 >> idx) & 1u) << 8);
                const uint32_t q1 = ((qw1 >> (8 * quad)) & 255u) | (((h1 >> idx) & 1u) << 8);
                const uint32_t s0 = (sv0 >> (4 * idx)) & 15u;
                const uint32_t s1 = (sv1 >> (4 * idx)) & 15u;
                const unsigned a0 = unsigned(iq3s_sign4(grid_g[q0], s0));
                const unsigned a1 = unsigned(iq3s_sign4(grid_g[q1], s1));
                #pragma unroll
                for (int t = 0; t < TILES; ++t) {
                    const unsigned xv = *reinterpret_cast<const unsigned*>(
                        codes + (t * 8 + g) * STAGED_STRIDE + grp * 32 + s * 16 + quad * 4);
                    mma8(acc[t][0], acc[t][1], a0, xv);
                    mma8(acc[t][2], acc[t][3], a1, xv);
                }
            }
            #pragma unroll
            for (int t = 0; t < TILES; ++t) {
                const int slot = t * 8 + quad * 2;
                const float x0 = scales[slot * 8 + grp], x1 = scales[(slot + 1) * 8 + grp];
                sum[t][0] = fmaf(float(acc[t][0]), db0 * x0, sum[t][0]);
                sum[t][1] = fmaf(float(acc[t][1]), db0 * x1, sum[t][1]);
                sum[t][2] = fmaf(float(acc[t][2]), db1 * x0, sum[t][2]);
                sum[t][3] = fmaf(float(acc[t][3]), db1 * x1, sum[t][3]);
            }
        }
        __syncthreads();
    }
    if constexpr (FIRST) {
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            const int s0 = t * 8 + quad * 2, s1 = s0 + 1;
            if (s0 < count) { stage[s0 * 128 + warp * 16 + g] = relu2c(sum[t][0]); stage[s0 * 128 + warp * 16 + g + 8] = relu2c(sum[t][2]); }
            if (s1 < count) { stage[s1 * 128 + warp * 16 + g] = relu2c(sum[t][1]); stage[s1 * 128 + warp * 16 + g + 8] = relu2c(sum[t][3]); }
        }
        __syncthreads();
        const int col_base = blockIdx.x * 128;
        for (int k = warp; k < count * 4; k += 8) {
            const int slot = k >> 2, blk = k & 3;
            const float v = stage[slot * 128 + blk * 32 + lane];
            const float s = warp_max(v) / 127.f;
            const int c = s > 0.f ? __float2int_rn(v / s) : 0;
            const int p = run.pair[slot];
            out_q.codes[size_t(p) * out_q.cp + col_base + blk * 32 + lane] = int8_t(max(-127, min(127, c)));
            if (!lane) out_q.scales[size_t(p) * out_q.sp + blockIdx.x * 4 + blk] = s;
        }
    } else {
        #pragma unroll
        for (int t = 0; t < TILES; ++t) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int slot = t * 8 + quad * 2 + c;
                if (slot >= count) continue;
                float* out = y + size_t(run.pair[slot]) * yp;
                out[r0] = sum[t][c]; out[r1] = sum[t][2 + c];
            }
        }
    }
}
template <bool FIRST>
__global__ void __launch_bounds__(256, 2) expert_iq3_tc(Mat m, const ExpertRuns* __restrict__ runs, Q8 x, Q8 out_q,
                                                        float* __restrict__ y, size_t yp) {
    union Shared {
        struct { alignas(16) int8_t codes[RUN_TOKENS * STAGED_STRIDE]; float scales[RUN_TOKENS * 8]; uint32_t grid[512]; } k;
        float stage[RUN_TOKENS * 128];
    };
    __shared__ Shared sh;
    if (blockIdx.y >= unsigned(runs->count)) return;
    for (int i = threadIdx.x; i < 512; i += 256) sh.k.grid[i] = iq3s_grid[i];
    __syncthreads();
    const ExpertRun& run = runs->run[blockIdx.y];
    if (run.count <= 8) expert_iq3_tc_body<FIRST, 1>(m, run, x, out_q, y, yp, sh.k.codes, sh.k.scales, sh.k.grid, sh.stage);
    else if (run.count <= 16) expert_iq3_tc_body<FIRST, 2>(m, run, x, out_q, y, yp, sh.k.codes, sh.k.scales, sh.k.grid, sh.stage);
    else if (run.count <= 24) expert_iq3_tc_body<FIRST, 3>(m, run, x, out_q, y, yp, sh.k.codes, sh.k.scales, sh.k.grid, sh.stage);
    else expert_iq3_tc_body<FIRST, 4>(m, run, x, out_q, y, yp, sh.k.codes, sh.k.scales, sh.k.grid, sh.stage);
}

// ---- Router & expert combine
__global__ void route(const float* __restrict__ logits, size_t lp, const float* __restrict__ bias, int rows,
                      int* __restrict__ ids, float* __restrict__ alpha) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    float s[16], key[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        s[i] = sigm(logits[size_t(r) * lp + e]);
        key[i] = s[i] + bias[e];
    }
    float chosen[TOP];
    #pragma unroll
    for (int k = 0; k < TOP; ++k) {
        float best = -INFINITY, val = 0.f; int id = 1 << 30;
        #pragma unroll
        for (int i = 0; i < 16; ++i) if (key[i] > best) { best = key[i]; id = i * 32 + lane; val = s[i]; }
        for (int d = 16; d; d >>= 1) {
            const float ob = __shfl_xor_sync(~0u, best, d), ov = __shfl_xor_sync(~0u, val, d);
            const int oid = __shfl_xor_sync(~0u, id, d);
            if (ob > best || (ob == best && oid < id)) { best = ob; id = oid; val = ov; }
        }
        if ((id & 31) == lane) key[id >> 5] = -INFINITY;
        chosen[k] = val;
        if (!lane) ids[r * TOP + k] = id;
    }
    if (!lane) {
        float total = 0.f;
        for (int k = 0; k < TOP; ++k) total += chosen[k];
        for (int k = 0; k < TOP; ++k) alpha[r * TOP + k] = chosen[k] / total * 3.16f;
    }
}
// Fused combine_experts + RMS norm over LATENT=768: 1 CTA per row, 256 threads (3 elements/thread). grid (rows), 256.
__global__ void combine_rms_experts(const float* __restrict__ out, const float* __restrict__ alpha,
                                    const float* __restrict__ w, float* __restrict__ y) {
    const int r = blockIdx.x, t = threadIdx.x;
    float a[TOP];
    #pragma unroll
    for (int k = 0; k < TOP; ++k) a[k] = alpha[r * TOP + k];
    float v[3], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = t + j * 256;
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < TOP; ++k) acc = fmaf(a[k], out[size_t(r * TOP + k) * LATENT + d], acc);
        v[j] = acc;
        ss = fmaf(acc, acc, ss);
    }
    const float inv = rsqrtf(block_sum(ss) / LATENT + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int d = t + j * 256;
        y[size_t(r) * LATENT + d] = v[j] * inv * w[d];
    }
}

// ---- Gated DeltaProduct
// Fused conv + history update (+ optional per-row snapshot to q.bank for speculative rollback). grid (QKV/256, requests).
__global__ void gdp_conv(const float* __restrict__ proj, size_t pp, const float* __restrict__ C, const Req* __restrict__ reqs,
                         int layer, float* __restrict__ conv, size_t cp) {
    const Req q = reqs[blockIdx.y];
    const int i = blockIdx.x * 256 + threadIdx.x;
    float* hist = q.state + size_t(layer) * GDP_LAYER + GDP_S;
    float h0 = hist[i], h1 = hist[QKV + i], h2 = hist[2 * QKV + i];
    const float4 cf = __ldg(reinterpret_cast<const float4*>(C) + i);
    const float c0 = cf.x, c1 = cf.y, c2 = cf.z, c3 = cf.w;
    for (int r = 0; r < q.rows; ++r) {
        const float x = proj[size_t(q.first + r) * pp + i];
        const float s = fmaf(c3, x, fmaf(c2, h2, fmaf(c1, h1, c0 * h0)));
        conv[size_t(q.first + r) * cp + i] = s * sigm(s);
        h0 = h1; h1 = h2; h2 = x;
        if (q.bank && r + 1 < q.rows) {
            float* bh = q.bank + size_t(r) * LANE_STATE + size_t(layer) * GDP_LAYER + GDP_S;
            bh[i] = h0; bh[QKV + i] = h1; bh[2 * QKV + i] = h2;
        }
    }
    hist[i] = h0; hist[QKV + i] = h1; hist[2 * QKV + i] = h2;
}
// L2 norm of each 128-wide Q/K head using 1 warp (32 lanes x float4 = 128 values, zero __syncthreads).
// grid (ceil((GH + GH*HH)/4), rows), 128 threads (4 heads per CTA).
__global__ void gdp_l2(float* __restrict__ conv, size_t cp) {
    const int head = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (head >= GH + GH * HH) return;
    float4* v = reinterpret_cast<float4*>(conv + size_t(blockIdx.y) * cp + head * GK);
    const float4 x = v[lane];
    const float ss = warp_sum(fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, x.w * x.w))));
    const float inv = rsqrtf(ss + 1e-6f);
    v[lane] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
}
// Chunked 16-lane GDP recurrence: 16 CTAs per head (4 value rows x 16 lanes = 64 threads, 8 floats/thread, 384 CTAs/req).
// Halves register pressure (~56 regs) and shared memory (8.5 KB with CH=4) so all 384 CTAs run at high occupancy.
// grid (GH * 16, requests), 64 threads.
__global__ void __launch_bounds__(64) gdp_recur(const float* __restrict__ conv, size_t cp, const float* __restrict__ ab, size_t abp,
                                                const float* __restrict__ alog, const float* __restrict__ dtb,
                                                const Req* __restrict__ reqs, int layer, float* __restrict__ o, size_t op) {
    constexpr int CH = 4;
    const int h = blockIdx.x >> 4, tile = blockIdx.x & 15;
    const int t = threadIdx.x, row_loc = t >> 4, seg = t & 15, i = tile * 4 + row_loc;
    const Req q = reqs[blockIdx.y];
    float* S = q.state + size_t(layer) * GDP_LAYER + (size_t(h) * GV + i) * GK + seg * 8;
    __shared__ float qs[CH][GK], ks[CH][HH * GK], vs[CH][HH * 4], dec[CH], bet[CH][HH];
    float s[8];
    const float4* S4 = reinterpret_cast<const float4*>(S);
    { const float4 v0 = S4[0], v1 = S4[1]; s[0] = v0.x; s[1] = v0.y; s[2] = v0.z; s[3] = v0.w; s[4] = v1.x; s[5] = v1.y; s[6] = v1.z; s[7] = v1.w; }
    const float A = -expf(alog[h]), dt = dtb[h];
    for (int r0 = 0; r0 < q.rows; r0 += CH) {
        const int cnt = min(CH, q.rows - r0);
        for (int u = t; u < cnt * GK; u += 64) qs[u >> 7][u & 127] = conv[size_t(q.first + r0 + (u >> 7)) * cp + h * GK + (u & 127)];
        for (int u = t; u < cnt * HH * GK; u += 64) ks[u / (HH * GK)][u % (HH * GK)] = conv[size_t(q.first + r0 + u / (HH * GK)) * cp + GQ + h * HH * GK + u % (HH * GK)];
        if (t < cnt * HH * 4) {
            const int rr = t / (HH * 4), rem = t % (HH * 4), p = rem >> 2, rl = rem & 3;
            vs[rr][rem] = conv[size_t(q.first + r0 + rr) * cp + GQ + GKK + h * HH * GV + p * GV + tile * 4 + rl];
        }
        if (t < cnt) {
            const float x = ab[size_t(q.first + r0 + t) * abp + h] + dt;
            dec[t] = expf(A * (x > 20.f ? x : log1pf(expf(x))));
            #pragma unroll
            for (int p = 0; p < HH; ++p) bet[t][p] = sigm(ab[size_t(q.first + r0 + t) * abp + GH + h * HH + p]);
        }
        __syncthreads();
        for (int rr = 0; rr < cnt; ++rr) {
            #pragma unroll
            for (int p = 0; p < HH; ++p) {
                const float decay = p == 0 ? dec[rr] : 1.f;
                const float* kp = ks[rr] + p * GK + seg * 8;
                float sk = 0.f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sk = fmaf(s[j], kp[j], sk);
                sk += __shfl_xor_sync(~0u, sk, 1);
                sk += __shfl_xor_sync(~0u, sk, 2);
                sk += __shfl_xor_sync(~0u, sk, 4);
                sk += __shfl_xor_sync(~0u, sk, 8);
                const float d = bet[rr][p] * (vs[rr][p * 4 + row_loc] - decay * sk);
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = fmaf(d, kp[j], decay * s[j]);
            }
            const float* qp = qs[rr] + seg * 8;
            float out = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) out = fmaf(s[j], qp[j], out);
            out += __shfl_xor_sync(~0u, out, 1);
            out += __shfl_xor_sync(~0u, out, 2);
            out += __shfl_xor_sync(~0u, out, 4);
            out += __shfl_xor_sync(~0u, out, 8);
            if (!seg) o[size_t(q.first + r0 + rr) * op + h * GV + i] = out * rsqrtf(float(GK));
            if (q.bank && r0 + rr + 1 < q.rows) {
                float4* B4 = reinterpret_cast<float4*>(q.bank + size_t(r0 + rr) * LANE_STATE + size_t(layer) * GDP_LAYER + (size_t(h) * GV + i) * GK + seg * 8);
                B4[0] = make_float4(s[0], s[1], s[2], s[3]);
                B4[1] = make_float4(s[4], s[5], s[6], s[7]);
            }
        }
        __syncthreads();
    }
    float4* S4o = reinterpret_cast<float4*>(S);
    S4o[0] = make_float4(s[0], s[1], s[2], s[3]);
    S4o[1] = make_float4(s[4], s[5], s[6], s[7]);
}
__global__ void gdp_restore(float* state, const float* bank, int n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    state[size_t(blockIdx.y) * GDP_LAYER + i] = bank[(size_t(n - 1) * GDP_LAYERS + blockIdx.y) * GDP_S + i];
}
__global__ void gdp_gate(const float* __restrict__ o, size_t op, const float* __restrict__ proj, size_t pp,
                         const float* __restrict__ w, float* __restrict__ y, size_t yp) {
    const int h = blockIdx.x, r = blockIdx.y, at = h * GV + threadIdx.x;
    const float z = proj[size_t(r) * pp + QKV + at];
    const float u = o[size_t(r) * op + at] * z * sigm(z);
    const float inv = rsqrtf(block_sum(u * u) / GV + 1e-5f);
    y[size_t(r) * yp + at] = u * inv * w[at];
}

// ---- Sparse MQA with the DSA indexer (6-bit K/V in VRAM or mapped host RAM + int8 index keys in VRAM)
struct KvLayer {
    uint8_t* kc; __half* ks; uint8_t* vc; __half* vs;         // hot KV in VRAM
    uint8_t* h_kc; __half* h_ks; uint8_t* h_vc; __half* h_vs; // zero-copy mapped host-RAM KV (device pointers)
    int8_t* ic; float* is;                                    // indexer keys (always in VRAM)
};
__device__ __forceinline__ size_t cell_at(const int* pages, int c) { return size_t(pages[c / PAGE]) * PAGE + c % PAGE; }
__device__ __forceinline__ int kv_cell_tag(const int* pages, const int* kv_pages, int c) {
    const int lp = c / PAGE, off = c % PAGE;
    const int kp = kv_pages[lp];
    return kp >= 0 ? (kp * PAGE + off) : ((pages[lp] * PAGE + off) | HOST_CELL_BIT);
}
__device__ __forceinline__ uint8_t kv_code(__half* scales, float y, int i) {
    const __half stored = __float2half_rn(warp_max(fabsf(y)) / 31.f);
    const float scale = __half2float(stored);
    const int code = scale > 0.f ? __float2int_rn(y / scale) : 0;
    if (!(i & 31)) scales[i / 32] = stored;
    return uint8_t(max(-31, min(31, code)) + 32);
}
__device__ __forceinline__ void pack_kv(uint8_t* dst, const uint8_t* codes, int i) {
    if (i < AD / 2) dst[i] = (codes[2 * i] & 15) | ((codes[2 * i + 1] & 15) << 4);
    else if (i < KV_CODES) {
        const uint8_t* c = codes + (i - AD / 2) * 4;
        dst[i] = (c[0] >> 4) | ((c[1] >> 4) << 2) | ((c[2] >> 4) << 4) | ((c[3] >> 4) << 6);
    }
}
__device__ __forceinline__ float kv_value(const uint8_t* codes, int d) {
    return float(int(((codes[d / 2] >> (4 * (d & 1))) & 15) | (((codes[AD / 2 + d / 4] >> (2 * (d & 3))) & 3) << 4)) - 32);
}
// Exact 3-instruction 6-bit -> FP16 unpack using IEEE-754 half exponent trick: 0x6400 | u == half(1024 + u) for u in [0..63].
__device__ __forceinline__ __half2 kv_pair_half2(const uint8_t* codes, int d_even, __half sc) {
    const unsigned lo = __ldg(codes + (d_even >> 1));
    const unsigned hi = __ldg(codes + AD / 2 + (d_even >> 2)) >> (2 * (d_even & 2));
    const unsigned u0 = (lo & 15u) | ((hi & 3u) << 4);
    const unsigned u1 = (lo >> 4) | (((hi >> 2) & 3u) << 4);
    const unsigned raw = 0x64006400u | u0 | (u1 << 16);
    const __half2 bias = *reinterpret_cast<const __half2*>(&raw);
    const __half2 centered = __hsub2(bias, __floats2half2_rn(1056.f, 1056.f));
    return __hmul2(centered, __half2half2(sc));
}
__global__ void dsa_write(const float* __restrict__ kvi, size_t kp, const float* __restrict__ knw, const float* __restrict__ knb,
                          const RowInfo* __restrict__ ri, const Req* __restrict__ reqs, KvLayer kv) {
    __shared__ uint8_t codes[2][AD];
    const int r = blockIdx.x, i = threadIdx.x;
    const RowInfo inf = ri[r];
    const Req rq = reqs[inf.req];
    const int lp = inf.pos / PAGE, off = inf.pos % PAGE;
    const size_t icell = size_t(rq.pages[lp]) * PAGE + off;
    const int kpg = rq.kv_pages[lp];
    const bool in_vram = kpg >= 0;
    const size_t kcell = in_vram ? (size_t(kpg) * PAGE + off) : icell;
    const float* x = kvi + size_t(r) * kp;
    codes[0][i] = kv_code((in_vram ? kv.ks : kv.h_ks) + kcell * 8, x[i], i);
    codes[1][i] = kv_code((in_vram ? kv.vs : kv.h_vs) + kcell * 8, x[AD + i], i);
    const float k = i < ID ? x[2 * AD + i] : 0.f;
    const float mean = block_sum(k) / ID;
    const float c = i < ID ? k - mean : 0.f;
    const float inv = rsqrtf(block_sum(c * c) / ID + 1e-6f);
    const float y = i < ID ? c * inv * knw[i] + knb[i] : 0.f;
    const float scale = block_max(fabsf(y)) / 127.f;
    if (i < ID) kv.ic[icell * ID + i] = int8_t(max(-127, min(127, scale > 0.f ? __float2int_rn(y / scale) : 0)));
    if (!i) kv.is[icell] = scale;
    __syncthreads();
    pack_kv((in_vram ? kv.kc : kv.h_kc) + kcell * KV_CODES, codes[0], i);
    pack_kv((in_vram ? kv.vc : kv.h_vc) + kcell * KV_CODES, codes[1], i);
}
struct alignas(16) IndexQuery { int8_t codes[IH * ID]; float scale[IH]; float weight[IH]; };
__global__ void index_query(const float* __restrict__ iq, size_t qp, const float* __restrict__ kvi, size_t kp, IndexQuery* out) {
    const int r = blockIdx.x, t = threadIdx.x;
    for (int a = 0; a < IH; ++a) {
        const float v = iq[size_t(r) * qp + a * ID + t];
        const float s = block_max(fabsf(v)) / 127.f;
        out[r].codes[a * ID + t] = int8_t(max(-127, min(127, s > 0.f ? __float2int_rn(v / s) : 0)));
        if (!t) out[r].scale[a] = s;
    }
    if (t < IH) out[r].weight[t] = kvi[size_t(r) * kp + 2 * AD + ID + t] * rsqrtf(float(IH * ID));
}
// Coalesced, request-shared decode indexer (fixed grid (144, nreq), 128 threads -> 0 bucket dependence in CUDA graphs).
// 8 lanes cooperatively read 1 KV cell (128B coalesced), sharing each cell across up to MAX_R rows of the same request.
template <int MAX_R>
__global__ void __launch_bounds__(128) index_scores_dec(const IndexQuery* __restrict__ q, const Req* __restrict__ reqs,
                                                        int r0, int n_rows, KvLayer kv, float* __restrict__ scores, size_t sp) {
    __shared__ int4 sq[MAX_R][IH][8];
    __shared__ float sqs[MAX_R][IH], sqw[MAX_R][IH];
    const Req rq = reqs[blockIdx.y];
    const int lo_r = max(rq.first, r0), hi_r = min(rq.first + rq.rows, r0 + n_rows);
    const int total_nr = hi_r - lo_r;
    if (total_nr <= 0) return;
    const int t = threadIdx.x, sub = t & 7, cell_in_cta = t >> 3;
    const int* pages = rq.pages;
    for (int off = 0; off < total_nr; off += MAX_R) {
        const int nr = min(MAX_R, total_nr - off);
        const int base_r = lo_r + off;
        const int first_pos = rq.pos + (base_r - rq.first);
        const int max_pos = first_pos + nr - 1;
        if (max_pos < TOPK) continue;
        for (int i = t; i < nr * IH * 8; i += 128) {
            const int lr = i / (IH * 8), rem = i % (IH * 8), a = rem >> 3, ch = rem & 7;
            sq[lr][a][ch] = reinterpret_cast<const int4*>(q[base_r - r0 + lr].codes + a * ID)[ch];
        }
        if (t < nr * IH) {
            const int lr = t / IH, a = t % IH;
            sqs[lr][a] = q[base_r - r0 + lr].scale[a];
            sqw[lr][a] = q[base_r - r0 + lr].weight[a];
        }
        __syncthreads();
        for (int c_base = blockIdx.x * 16; c_base <= max_pos; c_base += gridDim.x * 16) {
            const int c = c_base + cell_in_cta;
            const bool vc = c <= max_pos;
            int4 kk = make_int4(0, 0, 0, 0);
            float ks = 0.f;
            if (vc) {
                const size_t cell = size_t(pages[c_base / PAGE]) * PAGE + (c_base % PAGE) + cell_in_cta;
                kk = __ldg(reinterpret_cast<const int4*>(kv.ic + cell * ID) + sub);
                if (!sub) ks = __ldg(kv.is + cell);
            }
            for (int lr = 0; lr < nr; ++lr) {
                float s = 0.f;
                #pragma unroll
                for (int a = 0; a < IH; ++a) {
                    int d = dot16(kk, sq[lr][a][sub]);
                    d += __shfl_xor_sync(~0u, d, 1);
                    d += __shfl_xor_sync(~0u, d, 2);
                    d += __shfl_xor_sync(~0u, d, 4);
                    if (!sub) s = fmaf(sqw[lr][a], fmaxf(float(d) * (sqs[lr][a] * ks), 0.f), s);
                }
                if (!sub && c <= first_pos + lr) scores[size_t(base_r - r0 + lr) * sp + c] = s;
            }
        }
        __syncthreads();
    }
}
// Prefill multi-row INT8 Tensor Core indexer: 16 query rows (64 heads) x 64 KV cells per CTA, 256 threads.
// 100% coalesced KV reads (all 64 cells on the same 256-cell page), XOR-swizzled bank-conflict-free shared mem,
// and bit-exact head fmaf reduction. grid (ceil((max_pos+1)/64), ceil(n_rows/16)), 256 threads.
__global__ void __launch_bounds__(256) index_scores_tc(const IndexQuery* __restrict__ q, const RowInfo* __restrict__ ri,
                                                       const Req* __restrict__ reqs, int n_rows, KvLayer kv,
                                                       float* __restrict__ scores, size_t sp) {
    union Shared {
        struct {
            alignas(16) int8_t sq[64][128];
            alignas(16) int8_t sk[64][128];
        } m;
        float out[16][64];
    };
    __shared__ Shared sh;
    __shared__ float sqs[64], sqw[64], sks[64];
    const int r_base = blockIdx.y * 16, c_base = blockIdx.x * 64;
    const int last_r = min(r_base + 15, n_rows - 1);
    const int max_rpos = ri[last_r].pos;
    if (c_base > max_rpos) return;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, quad = lane & 3;
    const int* pages = reqs[ri[r_base].req].pages;
    const size_t cell0 = size_t(pages[c_base / PAGE]) * PAGE + (c_base % PAGE);
    const int valid_c = min(64, max_rpos - c_base + 1);
    for (int idx = t; idx < 512; idx += 256) {
        const int qv = idx >> 3, ch = idx & 7, r = r_base + (qv >> 2);
        int4 v = make_int4(0, 0, 0, 0);
        if (r < n_rows) v = reinterpret_cast<const int4*>(q[r].codes + (qv & 3) * ID)[ch];
        reinterpret_cast<int4*>(sh.m.sq[qv])[ch ^ (qv & 7)] = v;
    }
    for (int idx = t; idx < 512; idx += 256) {
        const int c_off = idx >> 3, ch = idx & 7;
        int4 v = make_int4(0, 0, 0, 0);
        if (c_off < valid_c) v = __ldg(reinterpret_cast<const int4*>(kv.ic + (cell0 + c_off) * ID) + ch);
        reinterpret_cast<int4*>(sh.m.sk[c_off])[ch ^ (c_off & 7)] = v;
    }
    if (t < 64) {
        const int r = r_base + (t >> 2), a = t & 3;
        sqs[t] = r < n_rows ? q[r].scale[a] : 0.f;
        sqw[t] = r < n_rows ? q[r].weight[a] : 0.f;
        sks[t] = t < valid_c ? __ldg(kv.is + cell0 + t) : 0.f;
    }
    __syncthreads();
    int acc[8][2] = {};
    #pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
        const int sw = (ch ^ g) * 4 + quad;
        const unsigned qa = reinterpret_cast<const unsigned*>(sh.m.sq[warp * 8 + g])[sw];
        #pragma unroll
        for (int tc = 0; tc < 8; ++tc) {
            const unsigned kb = reinterpret_cast<const unsigned*>(sh.m.sk[tc * 8 + g])[sw];
            mma8(acc[tc][0], acc[tc][1], qa, kb);
        }
    }
    const float qs = sqs[warp * 8 + g], qw = sqw[warp * 8 + g];
    const int g_base = g & 4;
    float res0[8], res1[8];
    #pragma unroll
    for (int tc = 0; tc < 8; ++tc) {
        const int c0 = tc * 8 + quad * 2, c1 = c0 + 1;
        const float p0 = fmaxf(float(acc[tc][0]) * (qs * sks[c0]), 0.f);
        const float p1 = fmaxf(float(acc[tc][1]) * (qs * sks[c1]), 0.f);
        float s0 = 0.f, s1 = 0.f;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int src = (g_base + a) * 4 + quad;
            const float wa = __shfl_sync(~0u, qw, src);
            s0 = fmaf(wa, __shfl_sync(~0u, p0, src), s0);
            s1 = fmaf(wa, __shfl_sync(~0u, p1, src), s1);
        }
        res0[tc] = s0; res1[tc] = s1;
    }
    __syncthreads();
    if ((g & 3) == 0) {
        const int r_loc = warp * 2 + (g >> 2);
        #pragma unroll
        for (int tc = 0; tc < 8; ++tc) {
            const int c0 = tc * 8 + quad * 2;
            sh.out[r_loc][c0] = res0[tc];
            sh.out[r_loc][c0 + 1] = res1[tc];
        }
    }
    __syncthreads();
    for (int idx = t; idx < 16 * 64; idx += 256) {
        const int r_loc = idx >> 6, c_off = idx & 63, r = r_base + r_loc;
        if (r < n_rows && c_base + c_off <= ri[r].pos)
            scores[size_t(r) * sp + c_base + c_off] = sh.out[r_loc][c_off];
    }
}
__device__ __forceinline__ unsigned score_key(float v) {
    const unsigned b = v == 0.f ? 0u : __float_as_uint(v);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}
__device__ __forceinline__ void hist_add_warp(int* hist, unsigned bin) {
    const unsigned active = __activemask();
    const unsigned match = __match_any_sync(active, bin);
    if ((threadIdx.x & 31) == (__ffs(match) - 1)) atomicAdd(hist + bin, __popc(match));
}
// Deterministic ascending bitonic sort of 2048 ints in shared memory with 1024 threads (~3 us).
__device__ __forceinline__ void bitonic_sort_2048(int* s, int t) {
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int p = (t & ~(j - 1)) * 2 + (t & (j - 1));
            const int q = p + j;
            const int a = s[p], b = s[q];
            const bool dir = (p & k) == 0;
            if ((a > b) == dir) { s[p] = b; s[q] = a; }
            __syncthreads();
        }
    }
}
// Find highest bin `b` such that sum_{j > b} hist[j] < need <= sum_{j >= b} hist[j]. Sets chosen_b, remaining, bin_cnt.
__device__ __forceinline__ void pick_hist_bin(const int* hist, int* part, int bins, int need, int t,
                                              int& chosen_b, int& remaining, int& bin_cnt) {
    const int per = bins / 256;
    if (t < 256) {
        int sum = 0;
        for (int j = 0; j < per; ++j) sum += hist[t * per + j];
        part[t] = sum;
    }
    __syncthreads();
    if (!t) {
        int taken = 0, g = 255;
        for (; g > 0; --g) { if (taken + part[g] >= need) break; taken += part[g]; }
        int b = g * per + per - 1;
        for (; b > g * per; --b) { if (taken + hist[b] >= need) break; taken += hist[b]; }
        chosen_b = b; remaining = need - taken; bin_cnt = hist[b];
    }
    __syncthreads();
}
// Shared helper: select `need` exact elements from `tie_k/tie_i[0..tie_n)` matching `prefix` (top 11 bits)
// and append their indices to `out_s[out_n..]`.
__device__ void select_from_ties(const unsigned* tie_k, const int* tie_i, int tie_n, unsigned b0, int need1,
                                 int* hist, int* part, int* out_s, int& out_n, int t) {
    __shared__ int sh_b, sh_rem, sh_cnt;
    // Pass 1 (bits 20..10)
    for (int i = t; i < 2048; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = t; i < tie_n; i += 1024) hist_add_warp(hist, (tie_k[i] >> 10) & 2047u);
    __syncthreads();
    pick_hist_bin(hist, part, 2048, need1, t, sh_b, sh_rem, sh_cnt);
    const unsigned prefix1 = (b0 << 11) | unsigned(sh_b);
    const int need2 = sh_rem, cnt1 = sh_cnt;
    if (cnt1 == need2) {
        for (int i = t; i < tie_n; i += 1024)
            if ((tie_k[i] >> 10) >= prefix1) out_s[atomicAdd(&out_n, 1)] = tie_i[i];
        __syncthreads();
        return;
    }
    // Pass 2 (bits 9..0) + emit strictly above prefix1
    for (int i = t; i < 1024; i += 1024) hist[i] = 0;
    __syncthreads();
    for (int i = t; i < tie_n; i += 1024) {
        const unsigned k = tie_k[i], p1 = k >> 10;
        if (p1 > prefix1) out_s[atomicAdd(&out_n, 1)] = tie_i[i];
        else if (p1 == prefix1) hist_add_warp(hist, k & 1023u);
    }
    __syncthreads();
    pick_hist_bin(hist, part, 1024, need2, t, sh_b, sh_rem, sh_cnt);
    const unsigned prefix2 = (prefix1 << 10) | unsigned(sh_b);
    const int need3 = sh_rem, cnt2 = sh_cnt;
    for (int i = t; i < tie_n; i += 1024) {
        const unsigned k = tie_k[i];
        if ((k >> 10) == prefix1 && k > prefix2) out_s[atomicAdd(&out_n, 1)] = tie_i[i];
    }
    __syncthreads();
    if (need3 <= 0) return;
    if (cnt2 == need3) {
        for (int i = t; i < tie_n; i += 1024)
            if (tie_k[i] == prefix2) out_s[atomicAdd(&out_n, 1)] = tie_i[i];
        __syncthreads();
        return;
    }
    // Exact float tie: deterministically pick the `need3` smallest cell indices among `tie_k == prefix2`.
    // Compact into hist[0..cnt2) (reuse hist[0..2047] if cnt2 <= 2048; else scan by index chunks).
    if (cnt2 <= 2048) {
        __shared__ int eq_n;
        if (!t) eq_n = 0;
        __syncthreads();
        for (int i = t; i < tie_n; i += 1024)
            if (tie_k[i] == prefix2) hist[atomicAdd(&eq_n, 1)] = tie_i[i];
        __syncthreads();
        for (int i = t; i < 2048; i += 1024) if (i >= eq_n) hist[i] = 0x7fffffff;
        __syncthreads();
        bitonic_sort_2048(hist, t);
        for (int i = t; i < need3; i += 1024) out_s[atomicAdd(&out_n, 1)] = hist[i];
        __syncthreads();
    } else {
        // Very rare: >2048 exact-equal floats in tie_k. Count how many have smaller index.
        for (int i = t; i < tie_n; i += 1024) {
            if (tie_k[i] != prefix2) continue;
            const int my_idx = tie_i[i];
            int smaller = 0;
            for (int j = 0; j < tie_n; ++j) if (tie_k[j] == prefix2 && tie_i[j] < my_idx) ++smaller;
            if (smaller < need3) out_s[atomicAdd(&out_n, 1)] = my_idx;
        }
        __syncthreads();
    }
}
// Fallback exact scan over global `scores[0..count)` given already-determined Pass-0 bin `b0` (and `out_s[0..out_n)`
// already holding every cell with `(k >> 21) > b0`). `above_s` and `equal_s` are 1024-int shared scratch arrays.
__device__ void select_fallback_global(const float* s, int count, unsigned b0, int need1,
                                       int* hist, int* part, int* out_s, int& out_n,
                                       int* above_s, int* equal_s, int t) {
    __shared__ int sh_b, sh_rem, sh_cnt;
    unsigned prefix = b0; int need = need1;
    for (int pass = 1; pass < 3; ++pass) {
        const int width = pass == 2 ? 10 : 11, shift = pass == 1 ? 10 : 0, bins = 1 << width;
        for (int i = t; i < bins; i += 1024) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < count; i += 1024) {
            const unsigned k = score_key(s[i]);
            if ((k >> (shift + width)) == prefix) hist_add_warp(hist, (k >> shift) & (bins - 1));
        }
        __syncthreads();
        pick_hist_bin(hist, part, bins, need, t, sh_b, sh_rem, sh_cnt);
        prefix = (prefix << width) | unsigned(sh_b);
        need = sh_rem;
    }
    const int length = (count + 1023) / 1024, lo = t * length, hi = min(count, lo + length);
    int more = 0, same = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = score_key(s[i]);
        more += ((k >> 21) == b0) && (k > prefix);
        same += (k == prefix);
    }
    above_s[t] = more; equal_s[t] = same;
    __syncthreads();
    int before = 0, ties = 0;
    const int base = t & ~31;
    for (int j = base; j < t; ++j) { before += above_s[j]; ties += equal_s[j]; }
    __syncthreads();
    if (!(t & 31)) {
        int a = 0, e = 0;
        for (int j = 0; j < 32 && t + j < 1024; ++j) { a += above_s[t + j]; e += equal_s[t + j]; }
        hist[t / 32] = a; hist[64 + t / 32] = e;
    }
    __syncthreads();
    for (int g = 0; g < t / 32; ++g) { before += hist[g]; ties += hist[64 + g]; }
    const int base_out = out_n;
    int at = base_out + before + min(ties, need);
    for (int i = lo; i < hi; ++i) {
        const unsigned k = score_key(s[i]);
        bool keep = ((k >> 21) == b0) && (k > prefix);
        if (k == prefix) { keep = ties < need; ++ties; }
        if (keep) out_s[at++] = i;
    }
    __syncthreads();
    if (!t) out_n = TOPK;
    __syncthreads();
}
// Fast 2-scan warp-aggregated exact top-2048 cell selection (prefill: 1 CTA per row, 1024 threads).
constexpr int PREFILL_TIE_CAP = 3072;
__global__ void __launch_bounds__(1024) select_cells(const float* __restrict__ scores, size_t sp, const RowInfo* __restrict__ ri,
                                                     int* __restrict__ lists) {
    __shared__ int hist[2048], part[256], out_s[TOPK];
    __shared__ unsigned tie_k[PREFILL_TIE_CAP];
    __shared__ int tie_i[PREFILL_TIE_CAP];
    __shared__ int sh_b, sh_rem, sh_cnt, out_n, tie_n;
    const int r = blockIdx.x, count = ri[r].pos + 1, t = threadIdx.x;
    if (count <= TOPK) return;
    const float* s = scores + size_t(r) * sp;
    int* out = lists + size_t(r) * TOPK;
    // Scan 1: Pass-0 histogram (top 11 bits) with warp aggregation
    for (int i = t; i < 2048; i += 1024) hist[i] = 0;
    if (!t) { out_n = 0; tie_n = 0; }
    __syncthreads();
    for (int i = t; i < count; i += 1024) hist_add_warp(hist, score_key(s[i]) >> 21);
    __syncthreads();
    pick_hist_bin(hist, part, 2048, TOPK, t, sh_b, sh_rem, sh_cnt);
    const unsigned b0 = unsigned(sh_b);
    const int need1 = sh_rem, tie_cnt = sh_cnt;
    // Scan 2: emit strictly above b0 directly into out_s, and compact == b0 if small
    if (tie_cnt == need1) {
        for (int i = t; i < count; i += 1024)
            if ((score_key(s[i]) >> 21) >= b0) out_s[atomicAdd(&out_n, 1)] = i;
        __syncthreads();
    } else if (tie_cnt <= PREFILL_TIE_CAP) {
        for (int i = t; i < count; i += 1024) {
            const unsigned k = score_key(s[i]), b = k >> 21;
            if (b > b0) out_s[atomicAdd(&out_n, 1)] = i;
            else if (b == b0) {
                const int p = atomicAdd(&tie_n, 1);
                tie_k[p] = k; tie_i[p] = i;
            }
        }
        __syncthreads();
        select_from_ties(tie_k, tie_i, tie_n, b0, need1, hist, part, out_s, out_n, t);
    } else {
        for (int i = t; i < count; i += 1024)
            if ((score_key(s[i]) >> 21) > b0) out_s[atomicAdd(&out_n, 1)] = i;
        __syncthreads();
        select_fallback_global(s, count, b0, need1, hist, part, out_s, out_n, tie_i, tie_i + 1024, t);
    }
    bitonic_sort_2048(out_s, t);
    out[t] = out_s[t];
    out[t + 1024] = out_s[t + 1024];
}
// Multi-CTA decode top-2048 selection (24 CTAs per row -> full GPU utilization on 1..16 rows, fixed grid for CUDA graphs).
constexpr int DEC_SEL_CTAS = 24;
constexpr int DEC_TIE_CAP = 16384;
struct SelMeta { int b0, need1, tie_cnt, out_n, tie_n, fallback, pad0, pad1; };
__global__ void select_dec_init(int* __restrict__ g_hist, SelMeta* __restrict__ meta, int n_rows) {
    const int r = blockIdx.x, t = threadIdx.x;
    for (int i = t; i < 2048; i += 256) g_hist[r * 2048 + i] = 0;
    if (!t) meta[r] = SelMeta{0, 0, 0, 0, 0, 0, 0, 0};
}
__global__ void __launch_bounds__(256) select_dec_hist(const float* __restrict__ scores, size_t sp,
                                                       const RowInfo* __restrict__ ri, int* __restrict__ g_hist) {
    __shared__ int sh[2048];
    const int r = blockIdx.y, count = ri[r].pos + 1, t = threadIdx.x;
    if (count <= TOPK) return;
    for (int i = t; i < 2048; i += 256) sh[i] = 0;
    __syncthreads();
    const float* s = scores + size_t(r) * sp;
    const int span = (count + DEC_SEL_CTAS - 1) / DEC_SEL_CTAS;
    const int lo = blockIdx.x * span, hi = min(count, lo + span);
    for (int i = lo + t; i < hi; i += 256) hist_add_warp(sh, score_key(s[i]) >> 21);
    __syncthreads();
    int* gh = g_hist + r * 2048;
    for (int i = t; i < 2048; i += 256) if (sh[i]) atomicAdd(gh + i, sh[i]);
}
__global__ void __launch_bounds__(256) select_dec_pick0(const int* __restrict__ g_hist, const RowInfo* __restrict__ ri,
                                                        SelMeta* __restrict__ meta) {
    __shared__ int part[256];
    __shared__ int sh_b, sh_rem, sh_cnt;
    const int r = blockIdx.x, t = threadIdx.x;
    if (ri[r].pos + 1 <= TOPK) return;
    pick_hist_bin(g_hist + r * 2048, part, 2048, TOPK, t, sh_b, sh_rem, sh_cnt);
    if (!t) {
        meta[r].b0 = sh_b;
        meta[r].need1 = sh_rem;
        meta[r].tie_cnt = sh_cnt;
        meta[r].fallback = (sh_cnt != sh_rem && sh_cnt > DEC_TIE_CAP) ? 1 : 0;
    }
}
__global__ void __launch_bounds__(256) select_dec_collect(const float* __restrict__ scores, size_t sp,
                                                          const RowInfo* __restrict__ ri, SelMeta* __restrict__ meta,
                                                          int* __restrict__ lists, unsigned* __restrict__ g_tie_k,
                                                          int* __restrict__ g_tie_i) {
    const int r = blockIdx.y, count = ri[r].pos + 1, t = threadIdx.x;
    if (count <= TOPK) return;
    const SelMeta m = meta[r];
    const unsigned b0 = unsigned(m.b0);
    const bool exact0 = (m.tie_cnt == m.need1);
    const bool collect_ties = !exact0 && !m.fallback;
    const float* s = scores + size_t(r) * sp;
    int* out = lists + size_t(r) * TOPK;
    unsigned* tk = g_tie_k + size_t(r) * DEC_TIE_CAP;
    int* ti = g_tie_i + size_t(r) * DEC_TIE_CAP;
    const int span = (count + DEC_SEL_CTAS - 1) / DEC_SEL_CTAS;
    const int lo = blockIdx.x * span, hi = min(count, lo + span);
    for (int i = lo + t; i < hi; i += 256) {
        const unsigned k = score_key(s[i]), b = k >> 21;
        if (b > b0 || (exact0 && b == b0)) {
            out[atomicAdd(&meta[r].out_n, 1)] = i;
        } else if (collect_ties && b == b0) {
            const int p = atomicAdd(&meta[r].tie_n, 1);
            tk[p] = k; ti[p] = i;
        }
    }
}
__global__ void __launch_bounds__(1024) select_dec_finish(const float* __restrict__ scores, size_t sp,
                                                          const RowInfo* __restrict__ ri, const SelMeta* __restrict__ meta,
                                                          int* __restrict__ lists, const unsigned* __restrict__ g_tie_k,
                                                          const int* __restrict__ g_tie_i) {
    __shared__ int hist[2048], part[256], out_s[TOPK], above_s[1024], equal_s[1024], out_n;
    const int r = blockIdx.x, count = ri[r].pos + 1, t = threadIdx.x;
    if (count <= TOPK) return;
    const SelMeta m = meta[r];
    int* out = lists + size_t(r) * TOPK;
    if (!t) out_n = m.out_n;
    if (t < m.out_n) out_s[t] = out[t];
    if (t + 1024 < m.out_n) out_s[t + 1024] = out[t + 1024];
    __syncthreads();
    if (m.tie_cnt != m.need1) {
        if (!m.fallback) {
            select_from_ties(g_tie_k + size_t(r) * DEC_TIE_CAP, g_tie_i + size_t(r) * DEC_TIE_CAP,
                             m.tie_n, unsigned(m.b0), m.need1, hist, part, out_s, out_n, t);
        } else {
            select_fallback_global(scores + size_t(r) * sp, count, unsigned(m.b0), m.need1, hist, part, out_s, out_n, above_s, equal_s, t);
        }
    }
    bitonic_sort_2048(out_s, t);
    out[t] = out_s[t];
    out[t + 1024] = out_s[t + 1024];
}
constexpr int PART = 2 + AD;
// WMMA FP16 Tensor Core sparse MQA attention: TC_TILE=64 cells per tile, 4 warps (128 threads).
// grid (ceil(min(max_pos+1, TOPK) / 64), rows), 128 threads.
__global__ void __launch_bounds__(128) attend(const float* __restrict__ q, size_t qp, const RowInfo* __restrict__ ri,
                                              const Req* __restrict__ reqs, const int* __restrict__ lists, KvLayer kv,
                                              float* __restrict__ part) {
    using namespace nvcuda;
    __shared__ __half Q_h[AH][AD];
    __shared__ __half KV_h[4][16][64];
    __shared__ float P_f[AH][TC_TILE];
    __shared__ __half P_h[AH][TC_TILE];
    __shared__ int cells[TC_TILE];
    const int r = blockIdx.y, tile = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const RowInfo inf = ri[r];
    const int n = inf.pos + 1, count = min(n, TOPK);
    if (tile * TC_TILE >= count) return;
    const int* pages = reqs[inf.req].pages;
    const int* kv_pages = reqs[inf.req].kv_pages;
    if (t < TC_TILE) {
        const int idx = tile * TC_TILE + t;
        cells[t] = idx < count ? kv_cell_tag(pages, kv_pages, n <= TOPK ? idx : lists[size_t(r) * TOPK + idx]) : -1;
    }
    for (int j = t; j < AH * AD; j += 128) Q_h[j / AD][j % AD] = __float2half_rn(q[size_t(r) * qp + j] * (1.f / 16.f));
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
    wmma::fill_fragment(acc_s, 0.f);
    for (int db = 0; db < 4; ++db) {
        const int d0 = db * 64, col0 = lane * 2;
        for (int c = 0; c < 16; ++c) {
            const int raw = cells[warp * 16 + c];
            if (raw >= 0) {
                const bool host = (raw & HOST_CELL_BIT) != 0;
                const size_t cell = size_t(raw & ~HOST_CELL_BIT);
                const uint8_t* kc = (host ? kv.h_kc : kv.kc) + cell * KV_CODES;
                const __half sc = __ldg((host ? kv.h_ks : kv.ks) + cell * 8 + ((d0 + col0) >> 5));
                *reinterpret_cast<__half2*>(&KV_h[warp][c][col0]) = kv_pair_half2(kc, d0 + col0, sc);
            } else {
                *reinterpret_cast<__half2*>(&KV_h[warp][c][col0]) = __floats2half2_rn(0.f, 0.f);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &Q_h[0][d0 + k * 16], AD);
            wmma::load_matrix_sync(fb, &KV_h[warp][0][k * 16], 64);
            wmma::mma_sync(acc_s, fa, fb, acc_s);
        }
        __syncwarp();
    }
    wmma::store_matrix_sync(&P_f[0][warp * 16], acc_s, TC_TILE, wmma::mem_row_major);
    __syncthreads();
    for (int hh = 0; hh < 4; ++hh) {
        const int h = warp * 4 + hh;
        const float v0 = cells[lane] >= 0 ? P_f[h][lane] : -INFINITY;
        const float v1 = cells[lane + 32] >= 0 ? P_f[h][lane + 32] : -INFINITY;
        const float m = warp_max(fmaxf(v0, v1));
        const float e0 = v0 == -INFINITY ? 0.f : expf(v0 - m);
        const float e1 = v1 == -INFINITY ? 0.f : expf(v1 - m);
        const float sum = warp_sum(e0 + e1);
        P_h[h][lane] = __float2half_rn(e0);
        P_h[h][lane + 32] = __float2half_rn(e1);
        if (!lane) {
            float* out = part + ((size_t(r) * AH + h) * TC_TILES + tile) * PART;
            out[0] = m; out[1] = sum;
        }
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc_o[j], 0.f);
    const int d0 = warp * 64, col0 = lane * 2;
    for (int cb = 0; cb < 4; ++cb) {
        for (int c = 0; c < 16; ++c) {
            const int raw = cells[cb * 16 + c];
            if (raw >= 0) {
                const bool host = (raw & HOST_CELL_BIT) != 0;
                const size_t cell = size_t(raw & ~HOST_CELL_BIT);
                const uint8_t* vc = (host ? kv.h_vc : kv.vc) + cell * KV_CODES;
                const __half sc = __ldg((host ? kv.h_vs : kv.vs) + cell * 8 + ((d0 + col0) >> 5));
                *reinterpret_cast<__half2*>(&KV_h[warp][c][col0]) = kv_pair_half2(vc, d0 + col0, sc);
            } else {
                *reinterpret_cast<__half2*>(&KV_h[warp][c][col0]) = __floats2half2_rn(0.f, 0.f);
            }
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
        wmma::load_matrix_sync(fp, &P_h[0][cb * 16], TC_TILE);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
            wmma::load_matrix_sync(fv, &KV_h[warp][0][j * 16], 64);
            wmma::mma_sync(acc_o[j], fp, fv, acc_o[j]);
        }
        __syncwarp();
    }
    float* tmp = reinterpret_cast<float*>(KV_h[warp]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::store_matrix_sync(tmp, acc_o[j], 16, wmma::mem_row_major);
        __syncwarp();
        for (int k = lane; k < 256; k += 32) {
            const int h = k >> 4, d = k & 15;
            part[((size_t(r) * AH + h) * TC_TILES + tile) * PART + 2 + d0 + j * 16 + d] = tmp[k];
        }
        __syncwarp();
    }
}
// FlashAttention-style online-softmax WMMA sparse MQA for prefill (1 CTA per row, 128 threads, 18.5 KB shared mem).
// Accumulates O in per-lane registers (o_reg[4][8]) -> eliminates O_s shared mem, part global traffic, and attend_merge.
// grid (n_rows), 128 threads.
__global__ void __launch_bounds__(128) attend_prefill(const float* __restrict__ q, size_t qp, const RowInfo* __restrict__ ri,
                                                      const Req* __restrict__ reqs, const int* __restrict__ lists, KvLayer kv,
                                                      float* __restrict__ out, size_t op) {
    using namespace nvcuda;
    union TileBuf { __half kv[4][16][64]; float pf[AH][TC_TILE]; };
    __shared__ __half Q_h[AH][AD];
    __shared__ TileBuf tb;
    __shared__ __half P_h[AH][TC_TILE];
    __shared__ float m_cur[AH], l_cur[AH], alpha_s[AH];
    __shared__ int cells[TC_TILE];
    const int r = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const RowInfo inf = ri[r];
    const int n = inf.pos + 1, count = min(n, TOPK);
    const int ntiles = (count + TC_TILE - 1) / TC_TILE;
    const int* pages = reqs[inf.req].pages;
    const int* kv_pages = reqs[inf.req].kv_pages;
    const int* rlist = (n > TOPK) ? (lists + size_t(r) * TOPK) : nullptr;
    for (int j = t; j < AH * AD; j += 128)
        Q_h[j / AD][j % AD] = __float2half_rn(q[size_t(r) * qp + j] * (1.f / 16.f));
    if (t < AH) { m_cur[t] = -INFINITY; l_cur[t] = 0.f; }
    __syncthreads();
    float o_reg[4][8] = {};
    const int d0_v = warp * 64, col0 = lane * 2;
    for (int tile = 0; tile < ntiles; ++tile) {
        if (t < TC_TILE) {
            const int idx = tile * TC_TILE + t;
            cells[t] = idx < count ? kv_cell_tag(pages, kv_pages, rlist ? rlist[idx] : idx) : -1;
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
        wmma::fill_fragment(acc_s, 0.f);
        for (int db = 0; db < 4; ++db) {
            const int d0 = db * 64;
            for (int c = 0; c < 16; ++c) {
                const int raw = cells[warp * 16 + c];
                if (raw >= 0) {
                    const bool host = (raw & HOST_CELL_BIT) != 0;
                    const size_t cell = size_t(raw & ~HOST_CELL_BIT);
                    const uint8_t* kc = (host ? kv.h_kc : kv.kc) + cell * KV_CODES;
                    const __half sc = __ldg((host ? kv.h_ks : kv.ks) + cell * 8 + ((d0 + col0) >> 5));
                    *reinterpret_cast<__half2*>(&tb.kv[warp][c][col0]) = kv_pair_half2(kc, d0 + col0, sc);
                } else {
                    *reinterpret_cast<__half2*>(&tb.kv[warp][c][col0]) = __floats2half2_rn(0.f, 0.f);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, &Q_h[0][d0 + k * 16], AD);
                wmma::load_matrix_sync(fb, &tb.kv[warp][0][k * 16], 64);
                wmma::mma_sync(acc_s, fa, fb, acc_s);
            }
            __syncwarp();
        }
        __syncthreads();
        wmma::store_matrix_sync(&tb.pf[0][warp * 16], acc_s, TC_TILE, wmma::mem_row_major);
        __syncthreads();
        for (int hh = 0; hh < 4; ++hh) {
            const int h = warp * 4 + hh;
            const float v0 = cells[lane] >= 0 ? tb.pf[h][lane] : -INFINITY;
            const float v1 = cells[lane + 32] >= 0 ? tb.pf[h][lane + 32] : -INFINITY;
            const float mt = warp_max(fmaxf(v0, v1));
            const float mo = m_cur[h];
            const float mn = fmaxf(mo, mt);
            const float al = mo == -INFINITY ? 0.f : expf(mo - mn);
            const float e0 = v0 == -INFINITY ? 0.f : expf(v0 - mn);
            const float e1 = v1 == -INFINITY ? 0.f : expf(v1 - mn);
            const float sum = warp_sum(e0 + e1);
            P_h[h][lane] = __float2half_rn(e0);
            P_h[h][lane + 32] = __float2half_rn(e1);
            if (!lane) { alpha_s[h] = al; m_cur[h] = mn; l_cur[h] = al * l_cur[h] + sum; }
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wmma::fill_fragment(acc_o[j], 0.f);
        for (int cb = 0; cb < 4; ++cb) {
            for (int c = 0; c < 16; ++c) {
                const int raw = cells[cb * 16 + c];
                if (raw >= 0) {
                    const bool host = (raw & HOST_CELL_BIT) != 0;
                    const size_t cell = size_t(raw & ~HOST_CELL_BIT);
                    const uint8_t* vc = (host ? kv.h_vc : kv.vc) + cell * KV_CODES;
                    const __half sc = __ldg((host ? kv.h_vs : kv.vs) + cell * 8 + ((d0_v + col0) >> 5));
                    *reinterpret_cast<__half2*>(&tb.kv[warp][c][col0]) = kv_pair_half2(vc, d0_v + col0, sc);
                } else {
                    *reinterpret_cast<__half2*>(&tb.kv[warp][c][col0]) = __floats2half2_rn(0.f, 0.f);
                }
            }
            __syncwarp();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, &P_h[0][cb * 16], TC_TILE);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, &tb.kv[warp][0][j * 16], 64);
                wmma::mma_sync(acc_o[j], fp, fv, acc_o[j]);
            }
            __syncwarp();
        }
        float* tmp = reinterpret_cast<float*>(tb.kv[warp]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::store_matrix_sync(tmp, acc_o[j], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int k = m * 32 + lane;
                const int h = k >> 4;
                o_reg[j][m] = fmaf(alpha_s[h], o_reg[j][m], tmp[k]);
            }
            __syncwarp();
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int k = m * 32 + lane;
            const int h = k >> 4, d = k & 15;
            out[size_t(r) * op + h * AD + d0_v + j * 16 + d] = o_reg[j][m] / l_cur[h];
        }
    }
}
__global__ void attend_merge(const float* __restrict__ part, const RowInfo* __restrict__ ri, float* __restrict__ out, size_t op) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const int tiles = (min(ri[r].pos + 1, TOPK) + TC_TILE - 1) / TC_TILE;
    const float* p = part + (size_t(r) * AH + h) * TC_TILES * PART;
    float m = -INFINITY;
    for (int j = 0; j < tiles; ++j) m = fmaxf(m, p[j * PART]);
    float den = 0.f, acc = 0.f;
    for (int j = 0; j < tiles; ++j) {
        const float f = p[j * PART + 1] > 0.f ? expf(p[j * PART] - m) : 0.f;
        den = fmaf(f, p[j * PART + 1], den);
        acc = fmaf(f, p[j * PART + 2 + d], acc);
    }
    out[size_t(r) * op + h * AD + d] = acc / den;
}

// ---- MTP helpers
// out[r] = [RMS_ew(e[r]); RMS_hw(h[r])] (6144 floats), optionally also Q8. grid (rows), 1024 threads.
__global__ void mtp_concat_norm(const float* __restrict__ e, const float* __restrict__ h,
                                const float* __restrict__ ew, const float* __restrict__ hw,
                                float* __restrict__ out, Q8 q, bool write_q8) {
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31;
    const float* er = e + size_t(r) * D;
    const float* hr = h + size_t(r) * D;
    float ev[3], hv[3], se = 0.f, sh = 0.f;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = t + j * 1024;
        ev[j] = er[i]; hv[j] = hr[i];
        se = fmaf(ev[j], ev[j], se); sh = fmaf(hv[j], hv[j], sh);
    }
    const float inve = rsqrtf(block_sum(se) / D + 1e-5f);
    const float invh = rsqrtf(block_sum(sh) / D + 1e-5f);
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = t + j * 1024;
        const float ye = ev[j] * inve * ew[i], yh = hv[j] * invh * hw[i];
        if (out) { out[size_t(r) * 2 * D + i] = ye; out[size_t(r) * 2 * D + D + i] = yh; }
        if (write_q8) {
            const float s0 = warp_max(fabsf(ye)) / 127.f;
            q.codes[size_t(r) * q.cp + i] = int8_t(max(-127, min(127, s0 > 0.f ? __float2int_rn(ye / s0) : 0)));
            if (!lane) q.scales[size_t(r) * q.sp + i / 32] = s0;
            const float s1 = warp_max(fabsf(yh)) / 127.f;
            q.codes[size_t(r) * q.cp + D + i] = int8_t(max(-127, min(127, s1 > 0.f ? __float2int_rn(yh / s1) : 0)));
            if (!lane) q.scales[size_t(r) * q.sp + (D + i) / 32] = s1;
        }
    }
}
// Write K and V of row r into its lane's MTP ring KV at (pos % MTP_WIN). kvi: [K 256 | V 256].
// grid (rows), 256 threads.
__global__ void mtp_write_kv(const float* __restrict__ kvi, size_t kp, const int* __restrict__ pos,
                             const int* __restrict__ lane_ids, KvLayer kv) {
    __shared__ uint8_t codes[2][AD];
    const int r = blockIdx.x, i = threadIdx.x;
    const size_t cell = size_t(lane_ids[r]) * MTP_WIN + size_t(pos[r] % MTP_WIN);
    const float* x = kvi + size_t(r) * kp;
    codes[0][i] = kv_code(kv.ks + cell * 8, x[i], i);
    codes[1][i] = kv_code(kv.vs + cell * 8, x[AD + i], i);
    __syncthreads();
    pack_kv(kv.kc + cell * KV_CODES, codes[0], i);
    pack_kv(kv.vc + cell * KV_CODES, codes[1], i);
}

// ---- Exact-bound 4-bit split-nibble LM head (zero extra VRAM vs Q8).
struct HeadSide { float center[STEP_ROWS][D / 32], spread[STEP_ROWS][D / 32]; };
struct Cand { float score; int id; };
__device__ __forceinline__ int signed_nibbles(unsigned v) { return int(__vsub4(v ^ 0x08080808u, 0x08080808u)); }
__device__ __forceinline__ int4 unpack_nibble_pair(uint2 h, uint2 l) {
    return make_int4(
        int(((h.x & 0x0f0f0f0fu) << 4) | (l.x & 0x0f0f0f0fu)),
        int((h.x & 0xf0f0f0f0u) | ((l.x >> 4) & 0x0f0f0f0fu)),
        int(((h.y & 0x0f0f0f0fu) << 4) | (l.y & 0x0f0f0f0fu)),
        int((h.y & 0xf0f0f0f0u) | ((l.y >> 4) & 0x0f0f0f0fu)));
}
__device__ __forceinline__ float head_exact_row(HeadMat m, int row, Q8 x, int r, int lane) {
    const int tiles = m.k / 16;
    const uint2* hi = m.hi + size_t(row) * tiles;
    const uint2* lo = m.lo + size_t(row) * tiles;
    const __half* ws = m.scales + size_t(row) * (m.k / 32);
    float acc = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const int4 w = unpack_nibble_pair(__ldg(hi + i), __ldg(lo + i));
        const int4 xa = reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp)[i];
        acc = fmaf(float(dot16(w, xa)), __half2float(__ldg(ws + (i >> 1))) * x.scales[size_t(r) * x.sp + (i >> 1)], acc);
    }
    return warp_sum(acc);
}
// grid (rows), D/32 = 96 threads.
__global__ void head_side(Q8 x, HeadSide* side) {
    const int r = blockIdx.x, b = threadIdx.x;
    const int8_t* c = x.codes + size_t(r) * x.cp + b * 32;
    int tot = 0, mag = 0;
    for (int j = 0; j < 32; ++j) { tot += c[j]; mag += abs(int(c[j])); }
    const float sc = 7.5f * x.scales[size_t(r) * x.sp + b];
    side->center[r][b] = sc * float(tot);
    side->spread[r][b] = sc * float(mag);
}
// Prepass reading only hi + scales (~half the head bytes). grid (ceil(n/4)), 128 threads.
template <int R> __global__ void __launch_bounds__(128) head_bounds(HeadMat m, Q8 x, int rows, const HeadSide* __restrict__ side,
                                                                    float* __restrict__ guess, float* __restrict__ upper) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= m.n) return;
    const int tiles = m.k / 16;
    const uint2* hi = m.hi + size_t(row) * tiles;
    const __half* ws = m.scales + size_t(row) * (m.k / 32);
    float est[R] = {}, bnd[R] = {};
    for (int i = lane; i < tiles; i += 32) {
        const uint2 h = __ldg(hi + i);
        const float f = __half2float(__ldg(ws + (i >> 1)));
        const int a = signed_nibbles(h.x & 0x0f0f0f0fu), b = signed_nibbles((h.x >> 4) & 0x0f0f0f0fu);
        const int c = signed_nibbles(h.y & 0x0f0f0f0fu), d = signed_nibbles((h.y >> 4) & 0x0f0f0f0fu);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const int4 xa = reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp)[i];
                int dot = __dp4a(a, xa.x, 0); dot = __dp4a(b, xa.y, dot); dot = __dp4a(c, xa.z, dot); dot = __dp4a(d, xa.w, dot);
                est[r] = fmaf(float(16 * dot), f * x.scales[size_t(r) * x.sp + (i >> 1)], est[r]);
                if (!(lane & 1)) {
                    est[r] = fmaf(f, side->center[r][i >> 1], est[r]);
                    bnd[r] = fmaf(f, side->spread[r][i >> 1], bnd[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float e = warp_sum(est[r]), b = warp_sum(bnd[r]);
            if (!lane) {
                guess[size_t(r) * m.n + row] = e;
                upper[size_t(r) * m.n + row] = e + b * 1.002f + 1e-5f * fabsf(e);
            }
        }
    }
}
// Shared-memory tiled 4-bit head prepass for multi-user decode (rows 5..16): avoids 117-reg spill & L1 thrashing (~4x faster on 4-way).
template <int R> __global__ void __launch_bounds__(128, 4) head_bounds_sh(HeadMat m, Q8 x, int rows, const HeadSide* __restrict__ side,
                                                                          float* __restrict__ guess, float* __restrict__ upper) {
    __shared__ int4 sh_x[R][32];
    __shared__ float sh_xs[R][16], sh_c[R][16], sh_s[R][16];
    const int t = threadIdx.x, lane = t & 31, row = blockIdx.x * 4 + (t >> 5);
    const bool valid = row < m.n;
    const int tiles = m.k / 16;
    const uint2* hi = m.hi + size_t(valid ? row : 0) * tiles;
    const __half* ws = m.scales + size_t(valid ? row : 0) * (m.k / 32);
    float est[R] = {}, bnd[R] = {};
    for (int c = 0; c < tiles; c += 32) {
        for (int idx = t; idx < rows * 32; idx += 128) {
            const int r = idx >> 5, j = idx & 31;
            sh_x[r][j] = __ldg(reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp) + c + j);
        }
        for (int idx = t; idx < rows * 16; idx += 128) {
            const int r = idx >> 4, j = idx & 15;
            const int b = (c >> 1) + j;
            sh_xs[r][j] = __ldg(x.scales + size_t(r) * x.sp + b);
            sh_c[r][j] = __ldg(&side->center[r][b]);
            sh_s[r][j] = __ldg(&side->spread[r][b]);
        }
        __syncthreads();
        if (valid) {
            const int i = c + lane, sb = lane >> 1;
            const uint2 h = __ldg(hi + i);
            const float f = __half2float(__ldg(ws + (i >> 1)));
            const int a = signed_nibbles(h.x & 0x0f0f0f0fu), b = signed_nibbles((h.x >> 4) & 0x0f0f0f0fu);
            const int cc = signed_nibbles(h.y & 0x0f0f0f0fu), d = signed_nibbles((h.y >> 4) & 0x0f0f0f0fu);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < rows) {
                    const int4 xa = sh_x[r][lane];
                    int dot = __dp4a(a, xa.x, 0); dot = __dp4a(b, xa.y, dot); dot = __dp4a(cc, xa.z, dot); dot = __dp4a(d, xa.w, dot);
                    est[r] = fmaf(float(16 * dot), f * sh_xs[r][sb], est[r]);
                    if (!(lane & 1)) {
                        est[r] = fmaf(f, sh_c[r][sb], est[r]);
                        bnd[r] = fmaf(f, sh_s[r][sb], bnd[r]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (!valid) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float e = warp_sum(est[r]), b = warp_sum(bnd[r]);
            if (!lane) {
                guess[size_t(r) * m.n + row] = e;
                upper[size_t(r) * m.n + row] = e + b * 1.002f + 1e-5f * fabsf(e);
            }
        }
    }
}
__global__ void argmax_rows(const float* __restrict__ logits, int n, int* __restrict__ best, float* __restrict__ value) {
    __shared__ float v[32]; __shared__ int id[32];
    const float* row = logits + size_t(blockIdx.x) * n;
    float m = -INFINITY; int at = 0;
    for (int i = threadIdx.x; i < n; i += 1024) if (row[i] > m) { m = row[i]; at = i; }
    for (int d = 16; d; d >>= 1) {
        const float om = __shfl_xor_sync(~0u, m, d); const int oi = __shfl_xor_sync(~0u, at, d);
        if (om > m || (om == m && oi < at)) { m = om; at = oi; }
    }
    if ((threadIdx.x & 31) == 0) { v[threadIdx.x >> 5] = m; id[threadIdx.x >> 5] = at; }
    __syncthreads();
    if (threadIdx.x < 32) {
        m = v[threadIdx.x]; at = id[threadIdx.x];
        for (int d = 16; d; d >>= 1) {
            const float om = __shfl_xor_sync(~0u, m, d); const int oi = __shfl_xor_sync(~0u, at, d);
            if (om > m || (om == m && oi < at)) { m = om; at = oi; }
        }
        if (!threadIdx.x) { best[blockIdx.x] = at; value[blockIdx.x] = m; }
    }
}
// Exact logit of the best-estimated token minus margin: no token below this can win or enter the sample. grid (rows), 32.
__global__ void zero_cand(int* __restrict__ lists, size_t stride) { lists[size_t(threadIdx.x) * stride] = 0; }
__global__ void head_threshold(HeadMat m, Q8 x, const int* __restrict__ best_id, const float* __restrict__ margin,
                               float* __restrict__ best_exact, float* __restrict__ thresh) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const float v = head_exact_row(m, best_id[r], x, r, lane);
    if (!lane) { best_exact[r] = v; thresh[r] = v - margin[r]; }
}
// Exact Q8 logit for every row whose upper bound reaches thresh[r], appended to lists[r]. grid (ceil(n/256)), 256.
template <int R> __global__ void __launch_bounds__(256) head_survivors(HeadMat m, Q8 x, int rows, const float* __restrict__ upper,
                                                                       const float* __restrict__ thresh, int* __restrict__ lists, int cap) {
    const int base = blockIdx.x * 256 + (threadIdx.x >> 5) * 32, lane = threadIdx.x & 31, row = base + lane;
    const size_t stride = 2 + 2 * size_t(cap);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= rows) break;
        const bool live = row < m.n && upper[size_t(r) * m.n + row] >= thresh[r];
        unsigned mask = __ballot_sync(~0u, live);
        while (mask) {
            const int target = base + __ffs(mask) - 1;
            mask &= mask - 1;
            const float val = head_exact_row(m, target, x, r, lane);
            if (!lane && val >= thresh[r]) {
                int* list = lists + size_t(r) * stride;
                const int at = atomicAdd(list, 1);
                if (at < cap) reinterpret_cast<Cand*>(list + 2)[at] = Cand{val, target};
            }
        }
    }
}
// Exact full head from split nibbles (for --dump or rare wide_draws fallback). grid (ceil(n/4)), 128 threads.
template <int R> __global__ void __launch_bounds__(128) head_full(HeadMat m, Q8 x, int rows, float* __restrict__ logits) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= m.n) return;
    const int tiles = m.k / 16;
    const uint2* hi = m.hi + size_t(row) * tiles;
    const uint2* lo = m.lo + size_t(row) * tiles;
    const __half* ws = m.scales + size_t(row) * (m.k / 32);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = lane; i < tiles; i += 32) {
        const int4 w = unpack_nibble_pair(__ldg(hi + i), __ldg(lo + i));
        const float f = __half2float(__ldg(ws + (i >> 1)));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const int4 xa = reinterpret_cast<const int4*>(x.codes + size_t(r) * x.cp)[i];
                acc[r] = fmaf(float(dot16(w, xa)), f * x.scales[size_t(r) * x.sp + (i >> 1)], acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (!lane) logits[size_t(r) * m.n + row] = s;
        }
    }
}
}  // namespace nc
