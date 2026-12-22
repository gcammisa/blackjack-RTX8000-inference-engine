// Included inside namespace nc. The vision tower borrows the prompt workspace between
// launches. Only the current projection (or the three FFN matrices) crosses PCIe.
namespace vision {
constexpr int W = 2048, F = 6144, H = 16, K = W / H, P = 14, RGB = 3 * P * P;

__global__ void unpack(__half* w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = __float2half(bf16f(__half_as_ushort(w[i])));
}

__global__ void patches(const unsigned char* pixels, __half* out, int cols) {
    const int p = blockIdx.x, i = threadIdx.x;
    if (i >= RGB) return;
    const int c = i / (P * P), y = p / cols * P + i / P % P, x = p % cols * P + i % P;
    const float mean[] = {.48145466f, .4578275f, .40821073f};
    const float sd[] = {.26862954f, .26130258f, .27577711f};
    out[p * RGB + i] = __float2half((pixels[(y * cols * P + x) * 3 + c] / 255.f - mean[c]) / sd[c]);
}

template<class T>
__global__ void norm(const float* x, const __half* w, T* y) {
    const int base = blockIdx.x * W;
    float sum = 0;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        float v = x[base + i];
        sum += v * v;
    }
    float inv = rsqrtf(block_sum(sum) / W + 1e-5f);
    for (int i = threadIdx.x; i < W; i += blockDim.x)
        y[base + i] = x[base + i] * inv * __half2float(w[i]);
}

__global__ void rotate(__half2* q, __half2* k, int cols) {
    const int p = blockIdx.x;
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        const int axis = j % (K / 2), col = axis >= K / 4;
        const int freq = (axis % (K / 4)) * 2 + col;
        float s, c;
        sincosf((col ? p % cols : p / cols) * powf(10000.f, -2.f * freq / K), &s, &c);
        const int i = p * (W / 2) + j;
        float2 a = __half22float2(q[i]), b = __half22float2(k[i]);
        q[i] = __floats2half2_rn(c*a.x - s*a.y, s*a.x + c*a.y);
        k[i] = __floats2half2_rn(c*b.x - s*b.y, s*b.x + c*b.y);
    }
}

__global__ void softmax(const float* in, __half* out, int n) {
    const float* a = in + blockIdx.x * n;
    __half* b = out + blockIdx.x * n;
    float m = -INFINITY, sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, a[i]);
    m = block_max(m);
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(a[i] - m);
    float inv = 1.f / block_sum(sum);
    for (int i = threadIdx.x; i < n; i += blockDim.x) b[i] = __float2half(expf(a[i] - m) * inv);
}

__global__ void swiglu_scale(const float* gate, const float* up, __half* out, float* scale) {
    const int row = blockIdx.x, base = row * F;
    float vals[F / 256];
    float amax = 0.f;
    #pragma unroll
    for (int k = 0; k < F / 256; ++k) {
        const int j = k * 256 + threadIdx.x;
        const float a = gate[base + j];
        const float v = a * sigm(a) * up[base + j];
        vals[k] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float m = block_max(amax);
    const float s = m > 16384.f ? m * (1.f / 16384.f) : 1.f;
    const float inv = 1.f / s;
    if (!threadIdx.x) scale[row] = s;
    #pragma unroll
    for (int k = 0; k < F / 256; ++k)
        out[base + k * 256 + threadIdx.x] = __float2half(vals[k] * inv);
}

__global__ void add_scaled(float* x, const float* delta, const float* scale) {
    const int row = blockIdx.x, base = row * W;
    const float s = scale[row];
    for (int j = threadIdx.x; j < W; j += blockDim.x)
        x[base + j] += delta[base + j] * s;
}

__global__ void merge(const __half* src, __half* dst, int nx) {
    int cell = blockIdx.x;
    for (int j = threadIdx.x; j < W * 4; j += blockDim.x) {
        int y = cell / nx * 2 + j / 2 % 2, x = cell % nx * 2 + j % 2;
        dst[cell * W * 4 + j] = src[(y * nx * 2 + x) * W + j / 4];
    }
}

__global__ void gelu(__half* v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = __half2float(v[i]);
    v[i] = __float2half(.5f * x * (1.f + tanhf(.79788456f * x * (1.f + .044715f*x*x))));
}

struct Tower {
    Gguf weights;
    cublasHandle_t blas;
    explicit Tower(const char* path, cublasHandle_t handle) : weights(path), blas(handle) {
        if (weights.strings["clip.projector_type"] != "nemochonk" || weights.numbers["clip.vision.block_count"] != 30)
            throw std::runtime_error("wrong vision projector");
        for (auto& [name, t] : weights.tensors)
            if (t.type != BF16) throw std::runtime_error("expected BF16 vision weights");
    }
    __half* load(__half* dest, const std::string& name, int count) {
        const auto& t = weights.at(name + ".weight");
        if (t.count() != size_t(count)) throw std::runtime_error("wrong vision shape: " + name);
        check(cudaMemcpyAsync(dest, t.data, t.bytes, cudaMemcpyHostToDevice), "vision weights");
        unpack<<<(count + 255) / 256, 256>>>(dest, count);
        return dest;
    }
    template<class T>
    void linear(const __half* x, const __half* w, T* y, int rows, int in, int out, float add = 0) {
        const float one = 1;
        blas_check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one,
            w, CUDA_R_16F, in, x, CUDA_R_16F, in, &add, y, sizeof(T)==4 ? CUDA_R_32F : CUDA_R_16F,
            out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vision linear");
    }
    void attend(__half* q, __half* k, __half* v, __half* o, __half* score, int n) {
        const float scale = 1.f / std::sqrt(float(K)), zero = 0, one = 1;
        // Full attention, tiled along the query axis. FP32 scores + FP16 probs fit in 32 MiB (<= 26.6 MiB).
        for (int i = 0; i < n; i += 24) {
            const int r = std::min(n-i, 24);
            float* sf = reinterpret_cast<float*>(score);
            const size_t sf_bytes = (size_t(H) * r * n * sizeof(float) + 255) & ~size_t(255);
            __half* sh = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(score) + sf_bytes);
            blas_check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, r, K, &scale,
                k, CUDA_R_16F, W, K, q+i*W, CUDA_R_16F, W, K, &zero, sf, CUDA_R_32F, n, n*r,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vision scores");
            softmax<<<H*r, 256>>>(sf, sh, n);
            blas_check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, K, r, n, &one,
                v, CUDA_R_16F, W, K, sh, CUDA_R_16F, n, n*r, &zero, o+i*W, CUDA_R_16F, W, K,
                H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vision values");
        }
    }
    std::vector<float> encode(Buffer& work, int nx, int ny, const std::vector<unsigned char>& rgb) {
        const int cells = nx * ny, n = cells * 4;
        Scratch sc(work);
        auto* x = sc.take<float>(n*W);
        auto* w = sc.take<__half>(4*W*W);
        auto att = sc;
        auto* q = att.take<__half>(n*W);
        auto* k = att.take<__half>(n*W);
        auto* v = att.take<__half>(n*W);
        auto* h = att.take<__half>(n*W);
        check(cudaMemcpyAsync(q, rgb.data(), rgb.size(), cudaMemcpyHostToDevice), "vision pixels");
        patches<<<n, 608>>>(reinterpret_cast<unsigned char*>(q), h, nx*2);
        linear(h, load(w, "vision_encoder.patch_conv", RGB*W), x, n, RGB, W);
        load(w, "vision_encoder.ln_pre", W);
        norm<<<n, 256>>>(x, w, x);
        for (int l = 0; l < 30; ++l) {
            const auto base = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            load(w, base+"attention_norm", W);
            norm<<<n, 256>>>(x, w, h);
            linear(h, load(w, base+"attention.wq", W*W), q, n, W, W);
            linear(h, load(w, base+"attention.wk", W*W), k, n, W, W);
            linear(h, load(w, base+"attention.wv", W*W), v, n, W, W);
            rotate<<<n, 256>>>(reinterpret_cast<__half2*>(q), reinterpret_cast<__half2*>(k), nx*2);
            attend(q, k, v, h, w, n);
            linear(h, load(w, base+"attention.wo", W*W), x, n, W, W, 1);
            // Reuse the attention buffers for the FFN, keeping all three matrices for every tile.
            // Keep gate/up in FP32 and dynamically scale SwiGLU per row into FP16 so high-contrast
            // screenshots cannot overflow half precision (layer 29 SwiGLU exceeds 65,504 on sharp UI text).
            auto ff = sc;
            auto* in = ff.take<__half>(n*W);
            auto* gate = ff.take<float>(1024*F);
            auto* up = ff.take<float>(1024*F);
            auto* sw = ff.take<__half>(1024*F);
            auto* row_scale = ff.take<float>(1024);
            load(w, base+"ffn_norm", W);
            norm<<<n, 256>>>(x, w, in);
            auto* a = load(w, base+"feed_forward.w1", W*F);
            auto* b = load(ff.take<__half>(W*F), base+"feed_forward.w2", W*F);
            auto* c = load(ff.take<__half>(W*F), base+"feed_forward.w3", W*F);
            for (int i = 0; i < n; i += 1024) {
                int r = std::min(1024, n-i);
                linear(in+i*W, a, gate, r, W, F);
                linear(in+i*W, c, up, r, W, F);
                swiglu_scale<<<r, 256>>>(gate, up, sw, row_scale);
                linear(sw, b, gate, r, F, W);
                add_scaled<<<r, 256>>>(x+i*W, gate, row_scale);
            }
        }
        load(w, "pre_mm_projector_norm", W);
        norm<<<n, 256>>>(x, w, q);
        merge<<<cells, 256>>>(q, k, nx);
        linear(k, load(w, "patch_merger.merging_layer", 4*W*W), q, cells, 4*W, W);
        linear(q, load(w, "vision_language_adapter.w_in", W*D), k, cells, W, D);
        gelu<<<cells*D/256, 256>>>(k);
        linear(k, load(w, "vision_language_adapter.w_out", D*D), x, cells, D, D);
        std::vector<float> rows(cells*D);
        check(cudaMemcpy(rows.data(), x, rows.size()*4, cudaMemcpyDeviceToHost), "vision output");
        for (float val : rows) if (!std::isfinite(val)) throw Refused("nonfinite vision output");
        return rows;
    }
};

inline std::string path(const std::string& name, int nx, int ny) {
    const char* dir = std::getenv("BJN_NC_IMAGE_DIR");
    if (!dir || name.size() != 40 || name.find_first_not_of("0123456789abcdef") != std::string::npos ||
        nx < 1 || ny < 1 || nx > 110 || ny > 110 || nx * ny > 3025) throw Refused("invalid image");
    return std::string(dir) + "/" + name;
}

struct Picture {
    int start, nx, ny;
    const float* rows;
    Picture(int pos, const std::string& name, int cols, int lines) : start(pos), nx(cols), ny(lines) {
        const int fd = open(path(name, nx, ny).c_str(), O_RDONLY | O_NOFOLLOW);
        struct stat st{};
        if (fd < 0) throw Refused("missing picture");
        void* p = MAP_FAILED;
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && size_t(st.st_size) == bytes())
            p = mmap(nullptr, bytes(), PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw Refused("invalid picture");
        rows = static_cast<const float*>(p);
    }
    ~Picture() { munmap(const_cast<float*>(rows), bytes()); }
    size_t bytes() const { return size_t(nx)*ny*D*sizeof(float); }
    int end() const { return start + (nx+1)*ny; }
};
using Pictures = std::map<int, std::unique_ptr<Picture>>;
} // namespace vision
