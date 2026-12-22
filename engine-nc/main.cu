// bjn-nc: NemoChonk-Nano-95B-A7B on one SM75 card, from a GGUF in Maya's layout (Mistral tensor names, IQ3_S experts,
// Q8_0 / BF16 trunk, inline MTP drafter). Forward pass: wide residual, Gated DeltaProduct, sparse MQA with the DSA
// indexer, latent shortcut MoE, and 3-step MTP speculative decoding.
//
//   bjn-nc MODEL-00001-of-0000N.gguf POOL                    the engine protocol on stdin / stdout
//   bjn-nc MODEL-00001-of-0000N.gguf POOL --ids 1,2,3 [-n N] [--copies C] [--drafts D] [--dump F]
//
// Protocol (as bjn-sm75): "R tag GEN|SPEC limit [t= k= p= m= s= r= l=] id..." runs on the conversation that
// already holds most of the prompt, "S name GEN|SPEC ..." on a named one; answers "@tag TOKEN id"..., then
// "@tag DONE n" or "@tag ERR why". "CANCEL tag", "SESSIONS", "DROP name", "QUIT".
#include "gguf.hpp"
#include "kernels.cuh"
#include "sampler.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <tuple>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <poll.h>
#include <sstream>
#include <thread>

namespace nc {
using Clock = std::chrono::steady_clock;
static double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };
struct Busy : std::runtime_error { using std::runtime_error::runtime_error; };
struct NoRoom : Busy { using Busy::Busy; };

// Sub-allocator over a pre-allocated device workspace (256-byte aligned).
struct Scratch {
    uint8_t* base = nullptr; size_t cap = 0, used = 0;
    Scratch(void* p, size_t bytes) : base(static_cast<uint8_t*>(p)), cap(bytes) {}
    explicit Scratch(Buffer& b) : base(b.as<uint8_t>()), cap(b.bytes) {}
    template <class T> T* take(size_t count) {
        used = (used + 255) & ~size_t(255);
        const size_t bytes = count * sizeof(T);
        if (used + bytes > cap) throw std::logic_error("workspace too small");
        T* p = reinterpret_cast<T*>(base + used);
        used += bytes;
        return p;
    }
};

#include "vision.cuh"

// Repack one expert of raw GGUF IQ3_S blocks into block-major [B, n] aligned SoA planes (exact same 110 B/block).
static void repack_iq3s_expert(const uint8_t* src, uint8_t* dst, int n, int B) {
    const size_t M = size_t(n) * B;
    uint8_t* qs = dst;
    uint8_t* signs = dst + M * 64;
    uint8_t* qh = dst + M * 96;
    uint8_t* sc = dst + M * 104;
    uint8_t* ds = dst + M * 108;
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < B; ++b) {
            const uint8_t* p = src + (size_t(r) * B + b) * 110;
            const size_t i = size_t(b) * n + r;
            std::memcpy(ds + i * 2, p, 2);
            std::memcpy(qs + i * 64, p + 2, 64);
            std::memcpy(qh + i * 8, p + 66, 8);
            std::memcpy(signs + i * 32, p + 74, 32);
            std::memcpy(sc + i * 4, p + 106, 4);
        }
    }
}

// ---- Weights
struct Layer {
    int mixer = -1, ffn = -1, gdp_index = -1, dsa_index = -1;
    bool gdp = false, moe = false, dense = false;
    float ar[3], aw[3], ak[3], fr[3], fw[3], fk[3], sr[3];
    const float* attn_norm = nullptr;
    Mat wq, wk, wv, wo, wo_gate, w_decay, w_beta;
    const float *conv = nullptr, *alog = nullptr, *dtb = nullptr, *o_norm = nullptr;
    Mat iq_b, ik, iw;
    const float *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;
    const float* ffn_norm = nullptr;
    Mat w1, w2, gate, down, up, e1, e2;
    const float *sc_norm = nullptr, *e_norm = nullptr, *bias = nullptr;
};
struct Mtp {
    bool present = false;
    const float *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
    Mat linear;
    Layer layer;
};

class Model {
    Buffer arena_;
    size_t used_ = 0;
    std::vector<uint8_t> staging_;

    void* take(size_t n) {
        used_ = (used_ + 255) & ~size_t(255);
        if (used_ + n > arena_.bytes) throw std::runtime_error("weight arena too small");
        void* p = arena_.as<uint8_t>() + used_;
        used_ += n;
        return p;
    }
    void upload(void* dst, const void* src, size_t n) { check(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice), "upload weights"); }
    const Tensor& t(int a, int b, const std::string& base) const {
        if (const Tensor* x = g.find("layers." + std::to_string(a) + "." + base)) return *x;
        if (b >= 0) if (const Tensor* x = g.find("layers." + std::to_string(b) + "." + base)) return *x;
        throw std::runtime_error("missing layers." + std::to_string(a) + "." + base);
    }
    static std::vector<float> floats(const Tensor& x) {
        std::vector<float> v(x.count());
        for (size_t i = 0; i < v.size(); ++i) {
            if (x.type == F32) std::memcpy(&v[i], x.data + 4 * i, 4);
            else if (x.type == BF16) { const uint32_t u = uint32_t(x.data[2 * i] | x.data[2 * i + 1] << 8) << 16; std::memcpy(&v[i], &u, 4); }
            else throw std::runtime_error("vector of unexpected type: " + x.name);
        }
        return v;
    }
    const float* vec(const std::vector<float>& v) {
        float* d = static_cast<float*>(take(v.size() * 4));
        upload(d, v.data(), v.size() * 4);
        return d;
    }
    const float* vec(const Tensor& x) { return vec(floats(x)); }
    Mat mat(const Tensor& x, int experts = 1) {
        Mat m; m.k = int(x.dims[0]); m.n = int(x.rows() / experts);
        if (x.type == Q8_0) {
            const size_t blocks = x.count() / 32;
            std::vector<uint8_t> codes(x.count());
            std::vector<uint16_t> scales(blocks);
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* s = x.data + b * 34;
                scales[b] = uint16_t(s[0] | s[1] << 8);
                std::memcpy(&codes[b * 32], s + 2, 32);
            }
            uint8_t* c = static_cast<uint8_t*>(take(codes.size()));
            __half* s = static_cast<__half*>(take(blocks * 2));
            upload(c, codes.data(), codes.size()); upload(s, scales.data(), blocks * 2);
            m.codes = c; m.scales = s; m.kind = KQ8;
        } else if (x.type == BF16) {
            const size_t cnt = x.count();
            std::vector<__half> h(cnt);
            for (size_t i = 0; i < cnt; ++i) {
                const uint32_t u = uint32_t(x.data[2 * i] | x.data[2 * i + 1] << 8) << 16;
                float f; std::memcpy(&f, &u, 4);
                h[i] = __float2half_rn(f);
            }
            uint8_t* c = static_cast<uint8_t*>(take(cnt * 2));
            upload(c, h.data(), cnt * 2);
            m.codes = c; m.kind = KF16;
        } else if (x.type == IQ3_S) {
            const size_t eb = x.bytes / experts;
            const int B = m.k / 256;
            if (staging_.size() < x.bytes) staging_.resize(x.bytes);
            const int nt = 8;
            std::vector<std::thread> workers;
            for (int t = 0; t < nt; ++t) {
                workers.emplace_back([&, t] {
                    for (int e = t; e < experts; e += nt)
                        repack_iq3s_expert(x.data + size_t(e) * eb, staging_.data() + size_t(e) * eb, m.n, B);
                });
            }
            for (auto& w : workers) w.join();
            uint8_t* c = static_cast<uint8_t*>(take(x.bytes));
            upload(c, staging_.data(), x.bytes);
            m.codes = c; m.kind = KIQ3; m.expert = eb;
        } else throw std::runtime_error("matrix of unexpected type: " + x.name);
        return m;
    }
    HeadMat head_mat(const Tensor& x) {
        if (x.type != Q8_0) throw std::runtime_error("output.weight must be Q8_0");
        HeadMat h; h.k = int(x.dims[0]); h.n = int(x.rows());
        const size_t blocks = x.count() / 32, tiles = x.count() / 16;
        std::vector<uint2> hi(tiles), lo(tiles);
        std::vector<uint16_t> scales(blocks);
        const int nt = 8;
        std::vector<std::thread> workers;
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&, t] {
                const size_t lo_b = blocks * t / nt, hi_b = blocks * (t + 1) / nt;
                for (size_t b = lo_b; b < hi_b; ++b) {
                    const uint8_t* s = x.data + b * 34;
                    scales[b] = uint16_t(s[0] | s[1] << 8);
                    for (int half = 0; half < 2; ++half) {
                        uint4 c; std::memcpy(&c, s + 2 + half * 16, 16);
                        const size_t idx = b * 2 + half;
                        hi[idx] = make_uint2(((c.x >> 4) & 0x0f0f0f0fu) | (c.y & 0xf0f0f0f0u),
                                             ((c.z >> 4) & 0x0f0f0f0fu) | (c.w & 0xf0f0f0f0u));
                        lo[idx] = make_uint2((c.x & 0x0f0f0f0fu) | ((c.y & 0x0f0f0f0fu) << 4),
                                             (c.z & 0x0f0f0f0fu) | ((c.w & 0x0f0f0f0fu) << 4));
                    }
                }
            });
        }
        for (auto& w : workers) w.join();
        uint2* dhi = static_cast<uint2*>(take(tiles * 8));
        uint2* dlo = static_cast<uint2*>(take(tiles * 8));
        __half* dsc = static_cast<__half*>(take(blocks * 2));
        upload(dhi, hi.data(), tiles * 8); upload(dlo, lo.data(), tiles * 8); upload(dsc, scales.data(), blocks * 2);
        h.hi = dhi; h.lo = dlo; h.scales = dsc;
        return h;
    }
    void factors(const Tensor& x, float* out, int kind) const {
        const auto v = floats(x);
        for (int s = 0; s < 3; ++s) {
            const float sg = 1.f / (1.f + std::exp(kind == 2 ? v[s] : -v[s]));
            out[s] = kind == 0 ? sg : kind == 1 ? 2.f * sg : 1.f - 0.1f * sg;
        }
    }
    void load(Layer& b) {
        const int m = b.mixer, f = b.ffn;
        factors(t(m, f, "attention_connection.reader.read_logit"), b.ar, 0);
        factors(t(m, f, "attention_connection.writer.write_logit"), b.aw, 1);
        factors(t(m, f, "attention_connection.writer.discount.retention_logit"), b.ak, 2);
        b.attn_norm = vec(t(m, f, "attention_norm.weight"));
        b.wq = mat(t(m, f, "attention.wq.weight"));
        b.wk = mat(t(m, f, "attention.wk.weight"));
        b.wv = mat(t(m, f, "attention.wv.weight"));
        b.wo = mat(t(m, f, "attention.wo.weight"));
        if (b.gdp) {
            b.wo_gate = mat(t(m, f, "attention.wo_gate.weight"));
            b.w_decay = mat(t(m, f, "attention.w_decay.weight"));
            b.w_beta = mat(t(m, f, "attention.w_beta.weight"));
            std::vector<float> conv;
            for (const char* part : {"q", "k", "v"}) {
                const auto c = floats(t(m, f, std::string("attention.") + part + "_conv1d.weight"));
                conv.insert(conv.end(), c.begin(), c.end());
            }
            if (conv.size() != size_t(QKV) * 4) throw std::runtime_error("unexpected GDP conv size");
            b.conv = vec(conv);
            b.alog = vec(t(m, f, "attention.decay.A_log"));
            b.dtb = vec(t(m, f, "attention.decay.dt_bias"));
            b.o_norm = vec(t(m, f, "attention.o_norm.weight"));
        } else {
            b.iq_b = mat(t(m, f, "attention.indexer.wq_b.weight"));
            b.ik = mat(t(m, f, "attention.indexer.wk.weight"));
            b.iw = mat(t(m, f, "attention.indexer.weights_proj.weight"));
            b.iqn_w = vec(t(m, f, "attention.indexer.q_input_norm.weight"));
            b.iqn_b = vec(t(m, f, "attention.indexer.q_input_norm.bias"));
            b.ikn_w = vec(t(m, f, "attention.indexer.k_norm.weight"));
            b.ikn_b = vec(t(m, f, "attention.indexer.k_norm.bias"));
        }
        if (f < 0) return;
        factors(t(m, f, "ffn_connection.reader.read_logit"), b.fr, 0);
        factors(t(m, f, "ffn_connection.writer.write_logit"), b.fw, 1);
        factors(t(m, f, "ffn_connection.writer.discount.retention_logit"), b.fk, 2);
        b.ffn_norm = vec(t(m, f, "ffn_norm.weight"));
        if (b.dense) {
            b.w1 = mat(t(m, f, "ffn.ffn.w1.weight"));
            b.w2 = mat(t(m, f, "ffn.ffn.w2.weight"));
            return;
        }
        factors(t(m, f, "shortcut_moe_reader.read_logit"), b.sr, 0);
        b.sc_norm = vec(t(m, f, "shortcut_moe_pre_norm.weight"));
        b.w1 = mat(t(m, f, "shared_experts.w1.weight"));
        b.w2 = mat(t(m, f, "shared_experts.w2.weight"));
        b.gate = mat(t(m, f, "gate.weight"));
        b.bias = vec(t(m, f, "router_biases"));
        b.down = mat(t(m, f, "routed_expert_down_proj.weight"));
        b.up = mat(t(m, f, "routed_expert_up_proj.weight"));
        b.e_norm = vec(t(m, f, "routed_expert_norm.weight"));
        b.e1 = mat(t(m, f, "experts.w1.weight"), N_EXPERT);
        b.e2 = mat(t(m, f, "experts.w2.weight"), N_EXPERT);
    }
    void load_mtp() {
        if (!g.find("mtp_linear.weight")) return;
        const std::string p = "mtp_layers.0.";
        mtp.norm_e = vec(g.at("mtp_norm_e.weight"));
        mtp.norm_h = vec(g.at("mtp_norm_h.weight"));
        mtp.norm_out = vec(g.at("mtp_norm.weight"));
        mtp.linear = mat(g.at("mtp_linear.weight"));
        Layer& b = mtp.layer;
        b.moe = true;
        b.attn_norm = vec(g.at(p + "attention_norm.weight"));
        b.wq = mat(g.at(p + "attention.wq.weight"));
        b.wk = mat(g.at(p + "attention.wk.weight"));
        b.wv = mat(g.at(p + "attention.wv.weight"));
        b.wo = mat(g.at(p + "attention.wo.weight"));
        b.ffn_norm = vec(g.at(p + "ffn_norm.weight"));
        b.sc_norm = vec(g.at(p + "shortcut_moe_pre_norm.weight"));
        b.w1 = mat(g.at(p + "shared_experts.w1.weight"));
        b.w2 = mat(g.at(p + "shared_experts.w2.weight"));
        b.gate = mat(g.at(p + "gate.weight"));
        b.bias = vec(g.at(p + "router_biases"));
        b.down = mat(g.at(p + "routed_expert_down_proj.weight"));
        b.up = mat(g.at(p + "routed_expert_up_proj.weight"));
        b.e_norm = vec(g.at(p + "routed_expert_norm.weight"));
        b.e1 = mat(g.at(p + "experts.w1.weight"), N_EXPERT);
        b.e2 = mat(g.at(p + "experts.w2.weight"), N_EXPERT);
        mtp.present = true;
    }

public:
    Gguf g;
    std::vector<Layer> layers;
    HeadMat head;
    Mtp mtp;
    const float* final_norm = nullptr;
    float readout[3];
    const Tensor* embedding = nullptr;

    explicit Model(const std::string& path, bool with_mtp = true) : g(path) {
        size_t need = 0;
        for (auto& [name, x] : g.tensors) {
            if (name == "tok_embeddings.weight" || name.find("qscale_weight") != std::string::npos) continue;
            if (!name.rfind("mtp", 0)) {
                if (!with_mtp || name.find("indexer") != std::string::npos) continue;
            }
            need += (x.count() <= 65536 ? x.count() * 4 : x.bytes) + 1024;
        }
        arena_.allocate(need);
        const std::string pattern = g.strings.at("nemochonk.hybrid_layer_pattern");
        int gdp = 0, dsa = 0;
        for (int i = 0; i < int(pattern.size()); ++i) {
            const char c = pattern[i];
            if (c == 'M' || c == '*') {
                Layer b; b.mixer = i; b.gdp = c == 'M';
                (b.gdp ? b.gdp_index : b.dsa_index) = b.gdp ? gdp++ : dsa++;
                layers.push_back(b);
            } else { layers.back().ffn = i; layers.back().moe = c == 'E'; layers.back().dense = c == '-'; }
        }
        if (gdp != GDP_LAYERS || dsa != DSA_LAYERS) throw std::runtime_error("unexpected layer pattern");
        for (Layer& b : layers) load(b);
        head = head_mat(g.at("output.weight"));
        final_norm = vec(g.at("norm.weight"));
        factors(g.at("wide_residual_readout.read_logit"), readout, 0);
        if (with_mtp) load_mtp();
        embedding = &g.at("tok_embeddings.weight");
        staging_.clear(); staging_.shrink_to_fit();
        std::fprintf(stderr, "bjn-nc: %zu layers%s, %.2f GiB of weights on the card\n",
                     layers.size(), mtp.present ? " + MTP" : "", used_ / 1073741824.0);
    }
    void embed(const int* ids, int rows, float* out, const vision::Pictures* pics = nullptr, int pos = 0) const {
        for (int r = 0; r < rows; ++r) {
            int id = ids[r];
            if (id < 0 && pics) {
                const auto& im = *std::prev(pics->upper_bound(pos+r))->second;
                int i = pos+r-im.start, y = i/(im.nx+1), x = i%(im.nx+1);
                if (x != im.nx) {
                    std::memcpy(out + size_t(r)*D, im.rows + size_t(y*im.nx+x)*D, D*sizeof(float));
                    continue;
                }
                id = y+1 == im.ny ? 13 : 12;
            }
            if (id < 0 || id >= VOCAB) throw std::logic_error("invalid embedding id");
            const uint8_t* row = embedding->data + size_t(id) * (D / 32) * 34;
            for (int b = 0; b < D / 32; ++b) {
                __half_raw hr; hr.x = uint16_t(row[b * 34] | row[b * 34 + 1] << 8);
                const float d = __half2float(__half(hr));
                for (int i = 0; i < 32; ++i) out[size_t(r) * D + b * 32 + i] = d * float(int8_t(row[b * 34 + 2 + i]));
            }
        }
    }
};

// ---- Conversations & speculative proposals
struct Checkpoint { int position = -1; bool milestone = false; uint64_t stamp = 0; Pinned state; };
struct Conversation {
    std::string name;
    std::vector<int> history;
    std::vector<int> pages;
    std::vector<int> kv_pages;
    int vram_kv_count = 0;
    int lane = -1, mirrored = 0;
    bool busy = false;
    const std::vector<int>* asked = nullptr;
    Pinned state;
    std::vector<Pinned> segments;
    std::vector<std::unique_ptr<Checkpoint>> checkpoints;
    Clock::time_point used = Clock::now();
    std::thread writer;
    std::atomic<int> written{0};
    size_t file_bytes = 0;
};
struct Lane {
    Buffer state, table, kv_table, last_h, mtp_pages;
    int synced = 0;
    bool has_h = false;
    Conversation* owner = nullptr;
};
struct Proposals {
    int n = 0;
    int ids[MAX_DRAFTS] = {};
    bool sampled[MAX_DRAFTS] = {};
    std::vector<Scored> tokens[MAX_DRAFTS];
    std::vector<double> probs[MAX_DRAFTS];
};
struct Job {
    enum Phase { Fresh, Read, Decode };
    std::string id, tag, name;
    bool routed = false, speculative = true;
    Conversation* conv = nullptr;
    std::vector<int> prompt;
    vision::Pictures pictures;
    Sampler sampler;
    Proposals proposals;
    int limit = 0, count = 0, reused = 0, elsewhere = 0;
    int attempts = 0, drafted = 0, kept_drafts = 0;
    Phase phase = Fresh;
    int read_at = 0, read_end = 0, mark = -1;
    int next = -1;
    bool cancelled = false, done = false, blocked = false, suspended = false;
    int suspensions = 0, need_pages = 0;
    Clock::time_point arrived = Clock::now(), since = arrived;
    double first_ms = -1, queued_ms = 0;
    std::vector<int> out;
};
struct Launch {
    std::vector<Req> reqs;
    std::vector<RowInfo> info;
    std::vector<int> tokens;
    std::vector<int> out;
    int max_pos = 0;
    void add(const Req& q, const int* ids) {
        reqs.push_back(q);
        for (int r = 0; r < q.rows; ++r) { info.push_back({int(reqs.size()) - 1, q.pos + r}); tokens.push_back(ids[r]); }
        max_pos = std::max(max_pos, q.pos + q.rows - 1);
    }
};

class Engine {
    static constexpr int PROJ = QKV + GH * GV;         // 18432
    static constexpr int KVI = 2 * AD + ID + 8;        // 648
    static constexpr int PAIRS = BLOCK_ROWS * TOP;
    static constexpr int CAND = 2048;
    static constexpr int milestone_ids = 131072, recent_checkpoints = 4, headroom = 256;

    struct KvHostLayer { uint8_t* kc = nullptr; __half* ks = nullptr; uint8_t* vc = nullptr; __half* vs = nullptr; };

    Model& M;
    cublasHandle_t blas = nullptr;
    int pool_cells, pages_total, vram_kv_pages = 0, vram_kv_cells = 0, context_cap, max_drafts;
    float draft_min = 0.65f;
    Buffer idx_mem, kv_mem, mtp_kv_mem;
    MappedPinned host_kv_mem;
    KvLayer kv[DSA_LAYERS]{}, mtp_kv{};
    KvHostLayer kv_host[DSA_LAYERS]{};
    std::vector<int> free_pages, free_vram_kv;
    std::vector<std::unique_ptr<Lane>> lanes;

    // One unified device workspace shared by prompt blocks (R, Rpre, x, xf, u + layer scratch)
    // and decode steps (tiny activations + rollback banks for up to 4 users x 3 drafts).
    Buffer big_work;
    Buffer qa_codes, qa_scales, plan_b, runs_b, reqs_d, info_d, dec_emb;
    Buffer head_rows, head_norm, head_side_b, guess, upper, best, bestv, best_exact, thresh, margin, cand;
    Buffer mtp_h0, mtp_h1, mtp_pos_d, mtp_lane_d;
    Pinned emb_h, seed_emb_h, meta_h, cand_h;
    uint64_t ticks = 0;
    bool use_graphs = true;
    struct DecKey {
        int rows, nreq, bucket;
        bool operator<(const DecKey& o) const { return std::tie(rows, nreq, bucket) < std::tie(o.rows, o.nreq, o.bucket); }
    };
    struct MtpKey {
        int rows, bucket, io_mode;
        bool operator<(const MtpKey& o) const { return std::tie(rows, bucket, io_mode) < std::tie(o.rows, o.bucket, o.io_mode); }
    };
    std::map<DecKey, cudaGraphExec_t> dec_graphs;
    std::map<MtpKey, cudaGraphExec_t> mtp_graphs;

    void clear_graphs() {
        cudaStreamSynchronize(cudaStreamPerThread);
        for (auto& [k, g] : dec_graphs) cudaGraphExecDestroy(g);
        for (auto& [k, g] : mtp_graphs) cudaGraphExecDestroy(g);
        dec_graphs.clear();
        mtp_graphs.clear();
        cudaDeviceGraphMemTrim(0);
    }

    cudaGraphExec_t instantiate_graph(cudaGraph_t graph, const char* what) {
        auto try_make = [&]() -> std::pair<cudaGraphExec_t, cudaError_t> {
            cudaGraphExec_t exec = nullptr;
            auto st = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            if (st == cudaSuccess) {
                st = cudaGraphUpload(exec, cudaStreamPerThread);
                if (st != cudaSuccess) {
                    cudaGraphExecDestroy(exec);
                    exec = nullptr;
                }
            }
            return {exec, st};
        };
        auto [exec, status] = try_make();
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            // Graphs are an optimization. Reclaim cached shapes before asking for
            // more memory, then fall back to the same kernels without capture.
            clear_graphs();
            std::tie(exec, status) = try_make();
            if (status == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                use_graphs = false;
                std::fprintf(stderr, "bjn-nc: CUDA graph memory exhausted; using direct launches\n");
            } else if (status == cudaSuccess) {
                std::fprintf(stderr, "bjn-nc: CUDA graph memory reclaimed from cached shapes\n");
            }
            std::fflush(stderr);
        }
        cudaGraphDestroy(graph);
        if (status == cudaErrorMemoryAllocation) return nullptr;
        check(status, what);
        return exec;
    }

    int pos_bucket(int max_pos) const {
        const int need = max_pos + 1;
        if (need <= 512) return 512;
        if (need <= TOPK) return TOPK;
        return TOPK + 1;
    }
    int mtp_bucket(int max_pos) const {
        const int need = max_pos + 1;
        if (need <= 256) return 256;
        if (need <= 512) return 512;
        if (need <= 1024) return 1024;
        return TOPK;
    }

    // ---- Projections
    Q8 qa_view(int k) { return Q8{qa_codes.as<int8_t>(), qa_scales.as<float>(), size_t(k), size_t(k / 32)}; }
    Q8 quantize(const float* src, size_t sp, int k, int rows) {
        Q8 q = qa_view(k);
        quantize_rows<<<dim3(k / 256, rows), 256>>>(src, sp, k, q);
        return q;
    }
    void gemm_f16(const __half* W, const __half* xh, int n, int k, int rows, float* y, size_t yp) {
        const float one = 1.f, zero = 0.f;
        blas_check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one,
                                W, CUDA_R_16F, k, xh, CUDA_R_16F, k, &zero,
                                y, CUDA_R_32F, int(yp), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_f16");
    }
    void project_q8_f16(const Mat& m, const __half* xh, int rows, float* y, size_t yp, __half* wf16) {
        const size_t tiles = size_t(m.n) * (m.k / 16);
        dequant_q8_f16<<<int((tiles + 255) / 256), 256>>>(m, wf16);
        gemm_f16(wf16, xh, m.n, m.k, rows, y, yp);
    }
    void project_q8_small(const Mat& m, Q8 q, int rows, float* y, size_t yp) {
        const int g = (m.n + 3) / 4;
        if (rows == 1) project_q8_dec<1><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows == 2) project_q8_dec<2><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows == 3) project_q8_dec<3><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows == 4) project_q8_dec<4><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows <= 6) project_q8_dec_sh<6><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows <= 8) project_q8_dec_sh<8><<<g, 128>>>(m, q, rows, y, yp);
        else if (rows <= 12) project_q8_dec_sh<12><<<g, 128>>>(m, q, rows, y, yp);
        else {
            for (int r = 0; r < rows; r += STEP_ROWS) {
                Q8 v = q; v.codes += size_t(r) * q.cp; v.scales += size_t(r) * q.sp;
                project_q8_dec_sh<STEP_ROWS><<<g, 128>>>(m, v, std::min(STEP_ROWS, rows - r), y + size_t(r) * yp, yp);
            }
        }
    }
    void project_f16_small(const Mat& m, const float* src, size_t sp, int rows, float* y, size_t yp) {
        const int g = (m.n + 3) / 4;
        if (rows == 1) project_f16_dec<1><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows == 2) project_f16_dec<2><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows == 3) project_f16_dec<3><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows == 4) project_f16_dec<4><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows <= 6) project_f16_dec_sh<6><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows <= 8) project_f16_dec_sh<8><<<g, 128>>>(m, src, sp, rows, y, yp);
        else if (rows <= 12) project_f16_dec_sh<12><<<g, 128>>>(m, src, sp, rows, y, yp);
        else {
            for (int r = 0; r < rows; r += STEP_ROWS)
                project_f16_dec_sh<STEP_ROWS><<<g, 128>>>(m, src + size_t(r) * sp, sp, std::min(STEP_ROWS, rows - r), y + size_t(r) * yp, yp);
        }
    }

    // ---- Main-model layers (taking sub-workspace `ws` after R, Rpre, x, xf, u and any rollback banks)
    void gdp(const Layer& l, int rows, int nreq, float* x, float* u, Scratch sc) {
        float* P = sc.take<float>(size_t(rows) * PROJ);
        float* C = sc.take<float>(size_t(rows) * QKV);
        float* AB = sc.take<float>(size_t(rows) * 96);
        float* O = sc.take<float>(size_t(rows) * GH * GV);
        float* G = sc.take<float>(size_t(rows) * GH * GV);
        if (rows >= TC_FLOOR) {
            __half* xh = sc.take<__half>(size_t(rows) * D);
            __half* wf16 = sc.take<__half>(size_t(GKK) * D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(x, D, D, xh, D);
            project_q8_f16(l.wq, xh, rows, P, PROJ, wf16);
            project_q8_f16(l.wk, xh, rows, P + GQ, PROJ, wf16);
            project_q8_f16(l.wv, xh, rows, P + GQ + GKK, PROJ, wf16);
            project_q8_f16(l.wo_gate, xh, rows, P + QKV, PROJ, wf16);
            gemm_f16(reinterpret_cast<const __half*>(l.w_decay.codes), xh, l.w_decay.n, D, rows, AB, 96);
            gemm_f16(reinterpret_cast<const __half*>(l.w_beta.codes), xh, l.w_beta.n, D, rows, AB + GH, 96);
        } else {
            const Q8 q = qa_view(D);
            const int g = (PROJ + 3) / 4;
            if (rows == 1) {
                project_q8_quad<1><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, 1, P, PROJ);
                project_f16_ab<1><<<96, 128>>>(l.w_decay, l.w_beta, x, D, 1, AB, 96);
            } else if (rows == 2) {
                project_q8_quad<2><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, 2, P, PROJ);
                project_f16_ab<2><<<96, 128>>>(l.w_decay, l.w_beta, x, D, 2, AB, 96);
            } else if (rows == 3) {
                project_q8_quad<3><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, 3, P, PROJ);
                project_f16_ab<3><<<96, 128>>>(l.w_decay, l.w_beta, x, D, 3, AB, 96);
            } else if (rows == 4) {
                project_q8_quad<4><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, 4, P, PROJ);
                project_f16_ab<4><<<96, 128>>>(l.w_decay, l.w_beta, x, D, 4, AB, 96);
            } else if (rows <= 6) {
                project_q8_quad_sh<6><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, rows, P, PROJ);
                project_f16_ab<6><<<96, 128>>>(l.w_decay, l.w_beta, x, D, rows, AB, 96);
            } else if (rows <= 8) {
                project_q8_quad_sh<8><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, rows, P, PROJ);
                project_f16_ab<8><<<96, 128>>>(l.w_decay, l.w_beta, x, D, rows, AB, 96);
            } else if (rows <= 12) {
                project_q8_quad_sh<12><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, rows, P, PROJ);
                project_f16_ab<12><<<96, 128>>>(l.w_decay, l.w_beta, x, D, rows, AB, 96);
            } else {
                project_q8_quad_sh<STEP_ROWS><<<g, 128>>>(l.wq, l.wk, l.wv, l.wo_gate, q, rows, P, PROJ);
                project_f16_ab<STEP_ROWS><<<96, 128>>>(l.w_decay, l.w_beta, x, D, rows, AB, 96);
            }
        }
        gdp_conv<<<dim3(QKV / 256, nreq), 256>>>(P, PROJ, l.conv, reqs_d.as<Req>(), l.gdp_index, C, QKV);
        gdp_l2<<<dim3((GH + GH * HH + 3) / 4, rows), 128>>>(C, QKV);
        gdp_recur<<<dim3(GH * 16, nreq), 64>>>(C, QKV, AB, 96, l.alog, l.dtb, reqs_d.as<Req>(), l.gdp_index, O, GH * GV);
        gdp_gate<<<dim3(GH, rows), GV>>>(O, GH * GV, P, PROJ, l.o_norm, G, GH * GV);
        if (rows >= TC_FLOOR) {
            __half* gh = sc.take<__half>(size_t(rows) * GH * GV);
            __half* wf16 = sc.take<__half>(size_t(D) * GH * GV);
            to_fp16<<<dim3(GH * GV / 256, rows), 256>>>(G, GH * GV, GH * GV, gh, GH * GV);
            project_q8_f16(l.wo, gh, rows, u, D, wf16);
        } else {
            project_q8_small(l.wo, quantize(G, GH * GV, GH * GV, rows), rows, u, D);
        }
    }
    void dsa(const Layer& l, int rows, int nreq, const Launch* L, int bucket, float* x, float* u, Scratch sc) {
        float* O = sc.take<float>(size_t(rows) * AH * AD);
        float* A = sc.take<float>(size_t(rows) * AH * AD);
        const size_t after_A = sc.used;
        float* K = sc.take<float>(size_t(rows) * KVI);
        float* lnx = sc.take<float>(size_t(rows) * D);
        float* iq = sc.take<float>(size_t(rows) * IH * ID);
        IndexQuery* iqs = sc.take<IndexQuery>(size_t(rows));
        const bool dense_block = L ? (L->max_pos + 1 <= TOPK) : (bucket <= TOPK);
        const bool flash_prefill = (rows >= 48);
        const size_t score_stride = L ? size_t((L->max_pos + 256) & ~255) : size_t(context_cap);
        int achunk = rows;
        if (rows < TC_FLOOR) {
            achunk = dense_block ? rows : std::min(rows, max_drafts <= 2 ? 12 : 8);
        } else if (dense_block) {
            achunk = flash_prefill ? rows : std::min(32, rows);
        } else {
            // Dynamically size prefill attention chunk from remaining workspace (reserve FP16 GEMM staging + slack).
            const size_t reserve = size_t(rows) * AH * AD * 2 + size_t(AH * AD) * D * 2 + (2ull << 20);
            const size_t avail = sc.cap > sc.used + reserve ? sc.cap - sc.used - reserve : (16ull << 20);
            const size_t per_row = (score_stride + TOPK + (flash_prefill ? 0 : size_t(AH) * TC_TILES * PART)) * 4 + 1024;
            achunk = std::max(8, std::min({rows, flash_prefill ? 128 : 64, int(avail / per_row)}));
        }
        float* scores = dense_block ? nullptr : sc.take<float>(size_t(achunk) * score_stride);
        int* lists = dense_block ? nullptr : sc.take<int>(size_t(achunk) * TOPK);
        float* part = flash_prefill ? nullptr : sc.take<float>(size_t(achunk) * AH * TC_TILES * PART);
        int* sel_hist = nullptr;
        SelMeta* sel_meta = nullptr;
        unsigned* sel_tk = nullptr;
        int* sel_ti = nullptr;
        if (!dense_block && rows < TC_FLOOR) {
            sel_hist = sc.take<int>(size_t(achunk) * 2048);
            sel_meta = sc.take<SelMeta>(size_t(achunk));
            sel_tk = sc.take<unsigned>(size_t(achunk) * DEC_TIE_CAP);
            sel_ti = sc.take<int>(size_t(achunk) * DEC_TIE_CAP);
        }
        const KvLayer& cache = kv[l.dsa_index];
        if (rows >= TC_FLOOR) {
            __half* xh = sc.take<__half>(size_t(rows) * AH * AD);
            __half* wf16 = sc.take<__half>(size_t(AH * AD) * D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(x, D, D, xh, D);
            project_q8_f16(l.wq, xh, rows, O, AH * AD, wf16);
            gemm_f16(reinterpret_cast<const __half*>(l.wk.codes), xh, AD, D, rows, K, KVI);
            gemm_f16(reinterpret_cast<const __half*>(l.wv.codes), xh, AD, D, rows, K + AD, KVI);
            gemm_f16(reinterpret_cast<const __half*>(l.ik.codes), xh, ID, D, rows, K + 2 * AD, KVI);
            gemm_f16(reinterpret_cast<const __half*>(l.iw.codes), xh, IH, D, rows, K + 2 * AD + ID, KVI);
            layer_norm_rows<<<rows, 256>>>(x, D, l.iqn_w, l.iqn_b, D, lnx, D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(lnx, D, D, xh, D);
            gemm_f16(reinterpret_cast<const __half*>(l.iq_b.codes), xh, IH * ID, D, rows, iq, IH * ID);
        } else {
            project_q8_small(l.wq, qa_view(D), rows, O, AH * AD);
            const int g = (2 * AD + ID + IH + 3) / 4;
            if (rows == 1) project_f16_kvi<1><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, 1, K, KVI);
            else if (rows == 2) project_f16_kvi<2><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, 2, K, KVI);
            else if (rows == 3) project_f16_kvi<3><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, 3, K, KVI);
            else if (rows == 4) project_f16_kvi<4><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, 4, K, KVI);
            else if (rows <= 6) project_f16_kvi_sh<6><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, rows, K, KVI);
            else if (rows <= 8) project_f16_kvi_sh<8><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, rows, K, KVI);
            else if (rows <= 12) project_f16_kvi_sh<12><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, rows, K, KVI);
            else project_f16_kvi_sh<STEP_ROWS><<<g, 128>>>(l.wk, l.wv, l.ik, l.iw, x, D, rows, K, KVI);
            layer_norm_rows<<<rows, 256>>>(x, D, l.iqn_w, l.iqn_b, D, lnx, D);
            project_f16_small(l.iq_b, lnx, D, rows, iq, IH * ID);
        }
        dsa_write<<<rows, 256>>>(K, KVI, l.ikn_w, l.ikn_b, info_d.as<RowInfo>(), reqs_d.as<Req>(), cache);
        index_query<<<rows, ID>>>(iq, IH * ID, K, KVI, iqs);
        for (int r0 = 0; r0 < rows; r0 += achunk) {
            const int n = std::min(achunk, rows - r0);
            int top = bucket - 1;
            if (L) {
                top = 0;
                for (int r = r0; r < r0 + n; ++r) top = std::max(top, L->info[r].pos);
            }
            const RowInfo* info = info_d.as<RowInfo>() + r0;
            if (top + 1 > TOPK) {
                if (rows < TC_FLOOR) {
                    if (L) index_scores_dec<STEP_ROWS><<<dim3(144, nreq), 128>>>(iqs + r0, reqs_d.as<Req>(), r0, n, cache, scores, score_stride);
                    else index_scores_dec<1 + MAX_DRAFTS><<<dim3(144, nreq), 128>>>(iqs + r0, reqs_d.as<Req>(), r0, n, cache, scores, score_stride);
                    select_dec_init<<<n, 256>>>(sel_hist, sel_meta, n);
                    select_dec_hist<<<dim3(DEC_SEL_CTAS, n), 256>>>(scores, score_stride, info, sel_hist);
                    select_dec_pick0<<<n, 256>>>(sel_hist, info, sel_meta);
                    select_dec_collect<<<dim3(DEC_SEL_CTAS, n), 256>>>(scores, score_stride, info, sel_meta, lists, sel_tk, sel_ti);
                    select_dec_finish<<<n, 1024>>>(scores, score_stride, info, sel_meta, lists, sel_tk, sel_ti);
                } else {
                    index_scores_tc<<<dim3((top + 64) / 64, (n + 15) / 16), 256>>>(iqs + r0, info, reqs_d.as<Req>(), n, cache, scores, score_stride);
                    select_cells<<<n, 1024>>>(scores, score_stride, info, lists);
                }
            }
            if (flash_prefill) {
                attend_prefill<<<n, 128>>>(O + size_t(r0) * AH * AD, AH * AD, info, reqs_d.as<Req>(), lists, cache, A + size_t(r0) * AH * AD, AH * AD);
            } else {
                const int tiles = (std::min(top + 1, TOPK) + TC_TILE - 1) / TC_TILE;
                attend<<<dim3(tiles, n), 128>>>(O + size_t(r0) * AH * AD, AH * AD, info, reqs_d.as<Req>(), lists, cache, part);
                attend_merge<<<dim3(AH, n), 256>>>(part, info, A + size_t(r0) * AH * AD, AH * AD);
            }
        }
        if (rows >= TC_FLOOR) {
            sc.used = after_A;
            __half* ah = sc.take<__half>(size_t(rows) * AH * AD);
            __half* wf16 = sc.take<__half>(size_t(D) * AH * AD);
            to_fp16<<<dim3(AH * AD / 256, rows), 256>>>(A, AH * AD, AH * AD, ah, AH * AD);
            project_q8_f16(l.wo, ah, rows, u, D, wf16);
        } else {
            project_q8_small(l.wo, quantize(A, AH * AD, AH * AD, rows), rows, u, D);
        }
    }
    void dense(const Layer& l, int rows, float* xf, float* u, Scratch sc) {
        float* hbuf = sc.take<float>(size_t(rows) * DENSE);
        if (rows >= TC_FLOOR) {
            __half* xh = sc.take<__half>(size_t(rows) * DENSE);
            __half* wf16 = sc.take<__half>(size_t(DENSE) * D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(xf, D, D, xh, D);
            project_q8_f16(l.w1, xh, rows, hbuf, DENSE, wf16);
            relu2_to_fp16<<<dim3(DENSE / 256, rows), 256>>>(hbuf, DENSE, DENSE, xh, DENSE);
            project_q8_f16(l.w2, xh, rows, u, D, wf16);
        } else {
            project_q8_small(l.w1, qa_view(D), rows, hbuf, DENSE);
            Q8 h = qa_view(DENSE);
            relu2_quantize_rows<<<dim3(DENSE / 256, rows), 256>>>(hbuf, DENSE, DENSE, h);
            project_q8_small(l.w2, h, rows, u, D);
        }
    }
    // MoE on xs (pre-mixer norm) and xf (post-mixer norm, already in qa when rows < TC_FLOOR).
    void moe_body(const Layer& l, int rows, float* xs, float* xf, float* u, Scratch sc) {
        const int pairs = rows * TOP;
        int8_t* qh_c = sc.take<int8_t>(size_t(pairs) * EXPERT);
        float* qh_s = sc.take<float>(size_t(pairs) * (EXPERT / 32));
        float* eo = sc.take<float>(size_t(pairs) * LATENT);
        float* rl = sc.take<float>(size_t(rows) * N_EXPERT);
        int* ids = sc.take<int>(size_t(pairs));
        float* alpha = sc.take<float>(size_t(pairs));
        float* z = sc.take<float>(size_t(rows) * LATENT);
        float* mixn = sc.take<float>(size_t(rows) * LATENT);
        float* u2 = sc.take<float>(size_t(rows) * D);
        Q8 qh{qh_c, qh_s, EXPERT, EXPERT / 32};
        if (rows >= TC_FLOOR) {
            __half* xh = sc.take<__half>(size_t(rows) * EXPERT);
            __half* wf16 = sc.take<__half>(size_t(EXPERT) * D);
            float* shbuf = sc.take<float>(size_t(rows) * EXPERT);
            to_fp16<<<dim3(D / 256, rows), 256>>>(xs, D, D, xh, D);
            gemm_f16(reinterpret_cast<const __half*>(l.gate.codes), xh, N_EXPERT, D, rows, rl, N_EXPERT);
            route<<<(rows + 7) / 8, 256>>>(rl, N_EXPERT, l.bias, rows, ids, alpha);
            gemm_f16(reinterpret_cast<const __half*>(l.down.codes), xh, LATENT, D, rows, z, LATENT);
            const Q8 qz = quantize(z, LATENT, LATENT, rows);
            check(cudaMemsetAsync(runs_b.p, 0, sizeof(int)), "runs");
            group_expert_runs<<<32, 256>>>(ids, pairs, runs_b.as<ExpertRuns>());
            const int max_r = std::min(MAX_RUNS, pairs);
            expert_iq3_tc<true><<<dim3(EXPERT / 128, max_r), 256>>>(l.e1, runs_b.as<ExpertRuns>(), qz, qh, nullptr, 0);
            expert_iq3_tc<false><<<dim3(LATENT / 128, max_r), 256>>>(l.e2, runs_b.as<ExpertRuns>(), qh, qh, eo, LATENT);
            combine_rms_experts<<<rows, 256>>>(eo, alpha, l.e_norm, mixn);
            to_fp16<<<dim3(LATENT / 256, rows), 256>>>(mixn, LATENT, LATENT, xh, LATENT);
            gemm_f16(reinterpret_cast<const __half*>(l.up.codes), xh, D, LATENT, rows, u, D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(xf, D, D, xh, D);
            project_q8_f16(l.w1, xh, rows, shbuf, EXPERT, wf16);
            relu2_to_fp16<<<dim3(EXPERT / 256, rows), 256>>>(shbuf, EXPERT, EXPERT, xh, EXPERT);
            project_q8_f16(l.w2, xh, rows, u2, D, wf16);
        } else {
            float* shbuf = sc.take<float>(size_t(rows) * EXPERT);
            project_q8_small(l.w1, qa_view(D), rows, shbuf, EXPERT);
            Q8 qsh = qa_view(EXPERT);
            relu2_quantize_rows<<<dim3(EXPERT / 256, rows), 256>>>(shbuf, EXPERT, EXPERT, qsh);
            project_q8_small(l.w2, qsh, rows, u2, D);
            project_f16_small(l.gate, xs, D, rows, rl, N_EXPERT);
            route<<<(rows + 7) / 8, 256>>>(rl, N_EXPERT, l.bias, rows, ids, alpha);
            project_f16_small(l.down, xs, D, rows, z, LATENT);
            const Q8 qz = quantize(z, LATENT, LATENT, rows);
            plan_experts<<<1, N_EXPERT>>>(ids, pairs, plan_b.as<ExpertPlan>());
            if (rows == 1) {
                expert_iq3_dec<true, 1, 2><<<dim3(EXPERT / 32, pairs), 128>>>(l.e1, plan_b.as<ExpertPlan>(), qz, qh, nullptr, 0);
                expert_iq3_dec<false, 1, 1><<<dim3(LATENT / 16, pairs), 128>>>(l.e2, plan_b.as<ExpertPlan>(), qh, qh, eo, LATENT);
            } else {
                expert_iq3_dec<true, DEC_USES, 2><<<dim3(EXPERT / 32, pairs), 128>>>(l.e1, plan_b.as<ExpertPlan>(), qz, qh, nullptr, 0);
                expert_iq3_dec<false, DEC_USES, 1><<<dim3(LATENT / 16, pairs), 128>>>(l.e2, plan_b.as<ExpertPlan>(), qh, qh, eo, LATENT);
            }
            combine_rms_experts<<<rows, 256>>>(eo, alpha, l.e_norm, mixn);
            project_f16_small(l.up, mixn, LATENT, rows, u, D);
        }
        add_rows<<<dim3(D / 256, rows), 256>>>(u, D, u2, D, D);
    }

    // ---- MTP drafter (seed KV only, or full forward for J=1..4 draft rows at once)
    // Populates MTP ring KV for `rows` positions using main hidden states `h_src` and following tokens `next_toks`.
    void mtp_seed(const float* h_src, const int* next_toks, const int* positions, const int* lane_ids, int rows, Scratch sc,
                  const vision::Pictures* pics = nullptr, bool async_dec = false) {
        if (!M.mtp.present || rows < 1) return;
        const Layer& l = M.mtp.layer;
        float* e_d = sc.take<float>(size_t(rows) * D);
        float* xm = sc.take<float>(size_t(rows) * D);
        float* xn = sc.take<float>(size_t(rows) * D);
        float* kvi = sc.take<float>(size_t(rows) * 2 * AD);
        float* host_emb = async_dec ? seed_emb_h.as<float>() : emb_h.as<float>();
        if (!async_dec) check(cudaStreamSynchronize(cudaStreamPerThread), "before mtp emb");
        M.embed(next_toks, rows, host_emb, pics, positions[0]+1);
        check(cudaMemcpyAsync(e_d, host_emb, size_t(rows) * D * 4, cudaMemcpyHostToDevice), "mtp emb");
        check(cudaMemcpyAsync(mtp_pos_d.p, positions, size_t(rows) * 4, cudaMemcpyHostToDevice), "mtp pos");
        check(cudaMemcpyAsync(mtp_lane_d.p, lane_ids, size_t(rows) * 4, cudaMemcpyHostToDevice), "mtp lane");
        if (rows >= TC_FLOOR) {
            float* eh = sc.take<float>(size_t(rows) * 2 * D);
            __half* xh = sc.take<__half>(size_t(rows) * 2 * D);
            __half* wf16 = sc.take<__half>(size_t(D) * 2 * D);
            Q8 dummy{nullptr, nullptr, 0, 0};
            mtp_concat_norm<<<rows, 1024>>>(e_d, h_src, M.mtp.norm_e, M.mtp.norm_h, eh, dummy, false);
            to_fp16<<<dim3(2 * D / 256, rows), 256>>>(eh, 2 * D, 2 * D, xh, 2 * D);
            project_q8_f16(M.mtp.linear, xh, rows, xm, D, wf16);
            rms_rows<<<rows, 256>>>(xm, D, l.attn_norm, D, xn, D);
            to_fp16<<<dim3(D / 256, rows), 256>>>(xn, D, D, xh, D);
            gemm_f16(reinterpret_cast<const __half*>(l.wk.codes), xh, AD, D, rows, kvi, 2 * AD);
            gemm_f16(reinterpret_cast<const __half*>(l.wv.codes), xh, AD, D, rows, kvi + AD, 2 * AD);
        } else {
            Q8 q = qa_view(2 * D);
            mtp_concat_norm<<<rows, 1024>>>(e_d, h_src, M.mtp.norm_e, M.mtp.norm_h, nullptr, q, true);
            project_q8_small(M.mtp.linear, q, rows, xm, D);
            rms_rows<<<rows, 256>>>(xm, D, l.attn_norm, D, xn, D);
            project_f16_small(l.wk, xn, D, rows, kvi, 2 * AD);
            project_f16_small(l.wv, xn, D, rows, kvi + AD, 2 * AD);
        }
        mtp_write_kv<<<rows, 256>>>(kvi, 2 * AD, mtp_pos_d.as<int>(), mtp_lane_d.as<int>(), mtp_kv);
    }
    // Pure GPU body of one MTP draft step + 131k draft head prepass (captured into mtp_graphs).
    void mtp_step_kernels(const float* h_src, int rows, int bucket, float* h_out) {
        Scratch sc(big_work);
        const Layer& l = M.mtp.layer;
        float* xm = sc.take<float>(size_t(rows) * D);
        float* xn = sc.take<float>(size_t(rows) * D);
        float* ym = sc.take<float>(size_t(rows) * D);
        float* xs = sc.take<float>(size_t(rows) * D);
        float* xf = sc.take<float>(size_t(rows) * D);
        float* um = sc.take<float>(size_t(rows) * D);
        float* O = sc.take<float>(size_t(rows) * AH * AD);
        float* A = sc.take<float>(size_t(rows) * AH * AD);
        float* kvi = sc.take<float>(size_t(rows) * 2 * AD);
        float* part = sc.take<float>(size_t(rows) * AH * TC_TILES * PART);
        Q8 q2 = qa_view(2 * D);
        mtp_concat_norm<<<rows, 1024>>>(dec_emb.as<float>(), h_src, M.mtp.norm_e, M.mtp.norm_h, nullptr, q2, true);
        project_q8_small(M.mtp.linear, q2, rows, xm, D);
        rms_rows<<<rows, 256>>>(xm, D, l.attn_norm, D, xn, D);
        project_q8_small(l.wq, quantize(xn, D, D, rows), rows, O, AH * AD);
        project_f16_small(l.wk, xn, D, rows, kvi, 2 * AD);
        project_f16_small(l.wv, xn, D, rows, kvi + AD, 2 * AD);
        mtp_write_kv<<<rows, 256>>>(kvi, 2 * AD, mtp_pos_d.as<int>(), mtp_lane_d.as<int>(), mtp_kv);
        const int tiles = (std::min(bucket, MTP_WIN) + TC_TILE - 1) / TC_TILE;
        attend<<<dim3(tiles, rows), 128>>>(O, AH * AD, info_d.as<RowInfo>(), reqs_d.as<Req>(), nullptr, mtp_kv, part);
        attend_merge<<<dim3(AH, rows), 256>>>(part, info_d.as<RowInfo>(), A, AH * AD);
        project_q8_small(l.wo, quantize(A, AH * AD, AH * AD, rows), rows, um, D);
        check(cudaMemcpyAsync(ym, xm, size_t(rows) * D * 4, cudaMemcpyDeviceToDevice, cudaStreamPerThread), "mtp y");
        add_rows<<<dim3(D / 256, rows), 256>>>(ym, D, um, D, D);
        rms_rows<<<rows, 256>>>(xm, D, l.sc_norm, D, xs, D);
        rms_rows<<<rows, 256>>>(ym, D, l.ffn_norm, D, xf, D);
        quantize(xf, D, D, rows);
        moe_body(l, rows, xs, xf, um, sc);
        add_rows<<<dim3(D / 256, rows), 256>>>(ym, D, um, D, D);
        rms_rows<<<rows, 256>>>(ym, D, M.mtp.norm_out, D, h_out, D);
        HeadMat dhead = M.head; dhead.n = MTP_VOCAB;
        head_prepass_kernels(dhead, quantize(h_out, D, D, rows), rows);
    }
    void run_mtp_step(const float* h_src, float* h_out, int io_mode, const int* next_toks, const int* positions,
                      const int* lane_ids, const std::vector<float>& margins, int rows, std::vector<float>& hthresh) {
        std::vector<Req> reqs(rows);
        std::vector<RowInfo> infos(rows);
        int top = 0;
        for (int r = 0; r < rows; ++r) {
            const int p = std::min(positions[r], MTP_WIN - 1);
            int* mp = lanes[lane_ids[r]]->mtp_pages.as<int>();
            reqs[r] = Req{r, 1, p, nullptr, nullptr, mp, mp};
            infos[r] = RowInfo{r, p};
            top = std::max(top, p);
        }
        const int bucket = mtp_bucket(top);
        M.embed(next_toks, rows, emb_h.as<float>());
        check(cudaMemcpyAsync(dec_emb.p, emb_h.p, size_t(rows) * D * 4, cudaMemcpyHostToDevice), "mtp emb");
        check(cudaMemcpyAsync(mtp_pos_d.p, positions, size_t(rows) * 4, cudaMemcpyHostToDevice), "mtp pos");
        check(cudaMemcpyAsync(mtp_lane_d.p, lane_ids, size_t(rows) * 4, cudaMemcpyHostToDevice), "mtp lane");
        check(cudaMemcpyAsync(reqs_d.p, reqs.data(), sizeof(Req) * rows, cudaMemcpyHostToDevice), "mtp reqs");
        check(cudaMemcpyAsync(info_d.p, infos.data(), sizeof(RowInfo) * rows, cudaMemcpyHostToDevice), "mtp info");
        check(cudaMemcpyAsync(margin.p, margins.data(), rows * 4, cudaMemcpyHostToDevice), "mtp margins");
        cudaGraphExec_t exec = nullptr;
        if (use_graphs) {
            const MtpKey key{rows, bucket, io_mode};
            auto it = mtp_graphs.find(key);
            if (it != mtp_graphs.end()) {
                exec = it->second;
            } else {
                cudaGraph_t graph = nullptr;
                check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "mtp capture");
                mtp_step_kernels(h_src, rows, bucket, h_out);
                check(cudaStreamEndCapture(cudaStreamPerThread, &graph), "mtp end capture");
                exec = instantiate_graph(graph, "mtp instantiate");
                if (exec) mtp_graphs.emplace(key, exec);
            }
        }
        if (exec) check(cudaGraphLaunch(exec, cudaStreamPerThread), "mtp launch");
        else mtp_step_kernels(h_src, rows, bucket, h_out);
        fetch_prepass(rows, hthresh);
    }

    // Pure GPU 40-layer body; when graph_prepass=true, also runs final RMS + Q8 + 4-bit head prepass inside the same graph.
    // Rollback banks sit at the END of big_work so Scratch always begins at offset 0 (independent of bank_slots).
    void forward_kernels(int rows, int nreq, const Launch* L, int bucket, size_t reserve_tail, const float* emb_src, bool graph_prepass) {
        Scratch sc(big_work.as<uint8_t>(), big_work.bytes - reserve_tail);
        float* Rr = sc.take<float>(size_t(rows) * 3 * D);
        float* Rpre = sc.take<float>(size_t(rows) * 3 * D);
        float* x = sc.take<float>(size_t(rows) * D);
        float* xf = sc.take<float>(size_t(rows) * D);
        float* u = sc.take<float>(size_t(rows) * D);
        embed_streams<<<dim3(D / 256, rows), 256>>>(emb_src ? emb_src : x, Rr);
        const bool small = rows < TC_FLOOR;
        Q8 qa = qa_view(D);
        read_norm<<<rows, 1024>>>(Rr, M.layers[0].ar[0], M.layers[0].ar[1], M.layers[0].ar[2], M.layers[0].attn_norm, x, D, qa, small);
        const size_t nL = M.layers.size();
        for (size_t i = 0; i < nL; ++i) {
            const Layer& l = M.layers[i];
            if (l.gdp) gdp(l, rows, nreq, x, u, sc); else dsa(l, rows, nreq, L, bucket, x, u, sc);
            if (l.ffn >= 0) {
                write_and_read_norm<<<rows, 1024>>>(Rr, nullptr, u, l.ak[0], l.ak[1], l.ak[2], l.aw[0], l.aw[1], l.aw[2],
                                                    l.fr[0], l.fr[1], l.fr[2], l.ffn_norm, xf, qa, small);
                if (l.dense) dense(l, rows, xf, u, sc);
                else {
                    read_norm<<<rows, 1024>>>(Rpre, l.sr[0], l.sr[1], l.sr[2], l.sc_norm, x, D, qa, false);
                    moe_body(l, rows, x, xf, u, sc);
                }
                if (i + 1 < nL) {
                    const Layer& nx = M.layers[i + 1];
                    write_and_read_norm<<<rows, 1024>>>(Rr, nx.moe ? Rpre : nullptr, u, l.fk[0], l.fk[1], l.fk[2], l.fw[0], l.fw[1], l.fw[2],
                                                        nx.ar[0], nx.ar[1], nx.ar[2], nx.attn_norm, x, qa, small);
                } else {
                    write_and_read_norm<<<rows, 1024>>>(Rr, nullptr, u, l.fk[0], l.fk[1], l.fk[2], l.fw[0], l.fw[1], l.fw[2],
                                                        M.readout[0], M.readout[1], M.readout[2], nullptr, x, qa, false);
                }
            } else {
                if (i + 1 < nL) {
                    const Layer& nx = M.layers[i + 1];
                    write_and_read_norm<<<rows, 1024>>>(Rr, nx.moe ? Rpre : nullptr, u, l.ak[0], l.ak[1], l.ak[2], l.aw[0], l.aw[1], l.aw[2],
                                                        nx.ar[0], nx.ar[1], nx.ar[2], nx.attn_norm, x, qa, small);
                } else {
                    write_and_read_norm<<<rows, 1024>>>(Rr, nullptr, u, l.ak[0], l.ak[1], l.ak[2], l.aw[0], l.aw[1], l.aw[2],
                                                        M.readout[0], M.readout[1], M.readout[2], nullptr, x, qa, false);
                }
            }
        }
        if (graph_prepass) {
            rms_rows<<<rows, 256>>>(x, D, M.final_norm, D, head_norm.as<float>(), D);
            head_prepass_kernels(M.head, quantize(head_norm.as<float>(), D, D, rows), rows);
        }
    }
    // Prompt-block forward (+ optional MTP KV seeding for the tail of the prompt).
    void forward_prompt(const Launch& L, const vision::Pictures& pics, int seed_from, const int* seed_next_toks, int seed_lane) {
        const int rows = int(L.tokens.size()), nreq = int(L.reqs.size());
        if (rows < 1 || rows > BLOCK_ROWS) throw std::logic_error("launch size");
        check(cudaStreamSynchronize(cudaStreamPerThread), "previous launch");
        Scratch sc(big_work);
        sc.take<float>(size_t(rows) * 3 * D);   // Rr
        sc.take<float>(size_t(rows) * 3 * D);   // Rpre
        float* x = sc.take<float>(size_t(rows) * D);
        float* xf = sc.take<float>(size_t(rows) * D);
        sc.take<float>(size_t(rows) * D);       // u
        M.embed(L.tokens.data(), rows, emb_h.as<float>(), &pics, L.info[0].pos);
        check(cudaMemcpyAsync(x, emb_h.p, size_t(rows) * D * 4, cudaMemcpyHostToDevice), "embedding");
        uint8_t* meta = meta_h.as<uint8_t>();
        const size_t info_at = sizeof(Req) * BLOCK_ROWS;
        std::memcpy(meta, L.reqs.data(), sizeof(Req) * nreq);
        std::memcpy(meta + info_at, L.info.data(), sizeof(RowInfo) * rows);
        check(cudaMemcpyAsync(reqs_d.p, meta, sizeof(Req) * nreq, cudaMemcpyHostToDevice), "requests");
        check(cudaMemcpyAsync(info_d.p, meta + info_at, sizeof(RowInfo) * rows, cudaMemcpyHostToDevice), "rows");
        forward_kernels(rows, nreq, &L, 0, 0, nullptr, false);
        if (seed_from >= 0 && M.mtp.present) {
            const int sn = rows - seed_from;
            rms_rows<<<sn, 256>>>(x + size_t(seed_from) * D, D, M.final_norm, D, xf, D);
            std::vector<int> posv(sn), lanv(sn, seed_lane);
            for (int i = 0; i < sn; ++i) posv[i] = L.info[seed_from + i].pos;
            mtp_seed(xf, seed_next_toks, posv.data(), lanv.data(), sn, sc, &pics);
        }
    }
    // Decode-step forward + 4-bit head prepass captured into ONE CUDA graph (all 800+ kernels in 1 launch!).
    void forward_decode(const Launch& L, int bank_slots, const std::vector<float>* margins, std::vector<float>& hthresh) {
        const int rows = int(L.tokens.size()), nreq = int(L.reqs.size());
        const size_t reserve_tail = size_t(bank_slots) * LANE_STATE * 4;
        const int bucket = pos_bucket(L.max_pos);
        M.embed(L.tokens.data(), rows, emb_h.as<float>());
        check(cudaMemcpyAsync(dec_emb.p, emb_h.p, size_t(rows) * D * 4, cudaMemcpyHostToDevice), "dec emb");
        uint8_t* meta = meta_h.as<uint8_t>();
        const size_t info_at = sizeof(Req) * BLOCK_ROWS;
        std::memcpy(meta, L.reqs.data(), sizeof(Req) * nreq);
        std::memcpy(meta + info_at, L.info.data(), sizeof(RowInfo) * rows);
        check(cudaMemcpyAsync(reqs_d.p, meta, sizeof(Req) * nreq, cudaMemcpyHostToDevice), "requests");
        check(cudaMemcpyAsync(info_d.p, meta + info_at, sizeof(RowInfo) * rows, cudaMemcpyHostToDevice), "rows");
        if (margins) {
            check(cudaMemcpyAsync(margin.p, margins->data(), rows * 4, cudaMemcpyHostToDevice), "margins");
            cudaGraphExec_t exec = nullptr;
            if (use_graphs) {
                const DecKey key{rows, nreq, bucket};
                auto it = dec_graphs.find(key);
                if (it != dec_graphs.end()) {
                    exec = it->second;
                } else {
                    const size_t max_tail = (M.mtp.present && max_drafts > 0) ? size_t(std::min(int(lanes.size()), 4)) * max_drafts * LANE_STATE * 4 : 0;
                    cudaGraph_t graph = nullptr;
                    check(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal), "dec capture");
                    forward_kernels(rows, nreq, nullptr, bucket, max_tail, dec_emb.as<float>(), true);
                    check(cudaStreamEndCapture(cudaStreamPerThread, &graph), "dec end capture");
                    exec = instantiate_graph(graph, "dec instantiate");
                    if (exec) dec_graphs.emplace(key, exec);
                }
            }
            if (exec) check(cudaGraphLaunch(exec, cudaStreamPerThread), "dec launch");
            else forward_kernels(rows, nreq, nullptr, bucket, reserve_tail, dec_emb.as<float>(), true);
            fetch_prepass(rows, hthresh);
        } else {
            // --dump mode: run trunk without prepass, leave head_norm ready for run_head_full().
            forward_kernels(rows, nreq, &L, 0, reserve_tail, dec_emb.as<float>(), false);
            Scratch sc(big_work.as<uint8_t>(), big_work.bytes - reserve_tail);
            sc.take<float>(size_t(rows) * 3 * D);
            sc.take<float>(size_t(rows) * 3 * D);
            float* x = sc.take<float>(size_t(rows) * D);
            rms_rows<<<rows, 256>>>(x, D, M.final_norm, D, head_norm.as<float>(), D);
        }
    }

    // ---- Context pool, RAM mirroring, suspension & disk persistence (sessions.inc)
public:
#include "sessions.inc"
private:
    Req req_of(Conversation& c, int rows, float* bank = nullptr) {
        Lane& l = *lanes[c.lane];
        if (l.synced < int(c.pages.size())) {
            const size_t n = c.pages.size() - l.synced;
            check(cudaMemcpyAsync(l.table.as<int>() + l.synced, c.pages.data() + l.synced, n * 4,
                                  cudaMemcpyHostToDevice), "page table");
            check(cudaMemcpyAsync(l.kv_table.as<int>() + l.synced, c.kv_pages.data() + l.synced, n * 4,
                                  cudaMemcpyHostToDevice), "kv page table");
            l.synced = int(c.pages.size());
        }
        return Req{0, rows, int(c.history.size()), l.state.as<float>(), bank, l.table.as<int>(), l.kv_table.as<int>()};
    }
    void checkpoint(Conversation& c, bool milestone) {
        const int pos = int(c.history.size());
        if (pos < 1) return;
        Checkpoint* slot = nullptr;
        int recent = 0;
        for (auto& k : c.checkpoints) {
            if (k->position == pos) { k->stamp = ++ticks; k->milestone = k->milestone || milestone; return; }
            if (k->position < 0) slot = k.get();
            else recent += !k->milestone;
        }
        if (!slot && (milestone || recent < recent_checkpoints)) {
            c.checkpoints.emplace_back(new Checkpoint);
            slot = c.checkpoints.back().get();
            slot->state.allocate(LANE_STATE * 4);
        }
        if (!slot) for (auto& k : c.checkpoints) if (!k->milestone && (!slot || k->stamp < slot->stamp)) slot = k.get();
        slot->position = pos; slot->milestone = milestone; slot->stamp = ++ticks;
        check(cudaMemcpyAsync(slot->state.p, lanes[c.lane]->state.p, LANE_STATE * 4, cudaMemcpyDeviceToHost), "checkpoint");
    }
    int locate(Job& j) {
        Conversation& c = *j.conv;
        const auto& p = j.prompt;
        const int last = int(p.size()) - 1;
        int common = 0;
        const int limit = std::min(int(c.history.size()), int(p.size()));
        while (common < limit && c.history[common] == p[common]) ++common;
        // A partial digest never suffices to reuse any cell of a picture.
        auto it = j.pictures.lower_bound(common);
        if (it != j.pictures.begin() && std::prev(it)->second->end() > common) common = std::prev(it)->first;
        int start = 0;
        Checkpoint* from = nullptr;
        if (common > 0 && common == int(c.history.size()) && common <= last) start = common;
        else for (auto& k : c.checkpoints)
            if (k->position > start && k->position <= std::min(common, last)) { start = k->position; from = k.get(); }
        Lane& l = *lanes[c.lane];
        l.has_h = false;
        if (from) {
            from->stamp = ++ticks;
            check(cudaMemcpyAsync(l.state.p, from->state.p, LANE_STATE * 4, cudaMemcpyHostToDevice), "restore checkpoint");
        } else if (!start) check(cudaMemsetAsync(l.state.p, 0, LANE_STATE * 4), "reset state");
        c.history.resize(start);
        c.mirrored = std::min(c.mirrored, start);
        for (auto& k : c.checkpoints) if (k->position > common) k->position = -1;
        j.mark = common > start && common < last ? common : -1;
        return start;
    }

    // ---- Split-nibble 4-bit exact-bound head over `head_mat` (`VOCAB` for main, `MTP_VOCAB` for drafts).
    void run_head_full(HeadMat hm, Q8 q, int rows) {
        const int g = (hm.n + 3) / 4;
        if (rows == 1) head_full<1><<<g, 128>>>(hm, q, 1, guess.as<float>());
        else if (rows == 2) head_full<2><<<g, 128>>>(hm, q, 2, guess.as<float>());
        else if (rows == 3) head_full<3><<<g, 128>>>(hm, q, 3, guess.as<float>());
        else if (rows == 4) head_full<4><<<g, 128>>>(hm, q, 4, guess.as<float>());
        else if (rows <= 8) head_full<8><<<g, 128>>>(hm, q, rows, guess.as<float>());
        else head_full<STEP_ROWS><<<g, 128>>>(hm, q, rows, guess.as<float>());
    }
    void head_prepass_kernels(HeadMat hm, Q8 q, int rows) {
        head_side<<<rows, D / 32>>>(q, head_side_b.as<HeadSide>());
        const int g = (hm.n + 3) / 4;
        if (rows == 1) head_bounds<1><<<g, 128>>>(hm, q, 1, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows == 2) head_bounds<2><<<g, 128>>>(hm, q, 2, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows == 3) head_bounds<3><<<g, 128>>>(hm, q, 3, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows == 4) head_bounds<4><<<g, 128>>>(hm, q, 4, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows <= 6) head_bounds_sh<6><<<g, 128>>>(hm, q, rows, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows <= 8) head_bounds_sh<8><<<g, 128>>>(hm, q, rows, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else if (rows <= 12) head_bounds_sh<12><<<g, 128>>>(hm, q, rows, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        else head_bounds_sh<STEP_ROWS><<<g, 128>>>(hm, q, rows, head_side_b.as<HeadSide>(), guess.as<float>(), upper.as<float>());
        argmax_rows<<<rows, 1024>>>(guess.as<float>(), hm.n, best.as<int>(), bestv.as<float>());
        head_threshold<<<rows, 32>>>(hm, q, best.as<int>(), margin.as<float>(), best_exact.as<float>(), thresh.as<float>());
        const size_t list = 2 + 2 * CAND;
        zero_cand<<<1, rows>>>(cand.as<int>(), list);
        const int gs = (hm.n + 255) / 256;
        if (rows == 1) head_survivors<1><<<gs, 256>>>(hm, q, 1, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
        else if (rows == 2) head_survivors<2><<<gs, 256>>>(hm, q, 2, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
        else if (rows == 3) head_survivors<3><<<gs, 256>>>(hm, q, 3, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
        else if (rows == 4) head_survivors<4><<<gs, 256>>>(hm, q, 4, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
        else if (rows <= 8) head_survivors<8><<<gs, 256>>>(hm, q, rows, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
        else head_survivors<STEP_ROWS><<<gs, 256>>>(hm, q, rows, upper.as<float>(), thresh.as<float>(), cand.as<int>(), CAND);
    }
    void fetch_prepass(int rows, std::vector<float>& hthresh) {
        const size_t list = 2 + 2 * CAND;
        hthresh.resize(rows);
        check(cudaMemcpyAsync(cand_h.p, cand.p, rows * list * 4, cudaMemcpyDeviceToHost), "candidates");
        check(cudaMemcpyAsync(hthresh.data(), thresh.p, rows * 4, cudaMemcpyDeviceToHost), "thresh");
        check(cudaStreamSynchronize(cudaStreamPerThread), "head prepass");
    }
    static float row_margin(const Sampler& s) {
        const float spread = s.temperature > 0 ? (s.min_p > 0 ? -s.temperature * std::log(s.min_p) : 16.f * s.temperature) : 0.f;
        return s.penalty() + spread + 1e-3f;
    }
    // Extract exact candidates for row r of the last prepass; returns false if full head is needed.
    bool row_candidates(int r, const Sampler& s, float bound, int n_vocab, std::vector<Scored>& c) const {
        const size_t list = 2 + 2 * CAND;
        const int* l = cand_h.as<int>() + r * list;
        if (l[0] <= 0 || l[0] > CAND) return false;
        const Scored* e = reinterpret_cast<const Scored*>(l + 2);
        c.assign(e, e + l[0]);
        s.penalize(c);
        return s.complete(c, bound, size_t(n_vocab));
    }

    // Batched MTP drafting for `drafters` (up to 4 jobs, up to `max_drafts` steps each).
    void draft_batch(const std::vector<Job*>& drafters) {
        if (drafters.empty() || !M.mtp.present || max_drafts <= 0) return;
        HeadMat dhead = M.head; dhead.n = MTP_VOCAB;
        const int J = int(drafters.size());
        std::vector<int> want(J), cur_tok(J), cur_pos(J), lane_ids(J);
        std::vector<Sampler::Mark> marks(J);
        int max_d = 0;
        for (int j = 0; j < J; ++j) {
            Job& job = *drafters[j];
            job.proposals.n = 0;
            const int left = job.limit - job.count - 1;
            const int room = context_cap - int(job.conv->history.size()) - 1;
            want[j] = std::max(0, std::min({max_drafts, left, room}));
            max_d = std::max(max_d, want[j]);
            cur_tok[j] = job.next;
            cur_pos[j] = int(job.conv->history.size()) - 1;
            lane_ids[j] = job.conv->lane;
            marks[j] = job.sampler.mark();
            check(cudaMemcpyAsync(mtp_h0.as<float>() + size_t(j) * D, lanes[lane_ids[j]]->last_h.p, D * 4,
                                  cudaMemcpyDeviceToDevice), "mtp h0");
        }
        if (!max_d) return;
        float *h_in = mtp_h0.as<float>(), *h_out = mtp_h1.as<float>();
        for (int step = 0; step < max_d; ++step) {
            std::vector<int> active;
            for (int j = 0; j < J; ++j) if (step < want[j]) active.push_back(j);
            const int na = int(active.size());
            if (!na) break;
            std::vector<int> toks(na), poss(na), lids(na);
            std::vector<float> margins(na);
            // Pack active h_in contiguously if some jobs dropped out (rare: different budgets/EOS).
            float* hin_use = h_in;
            if (na < J) {
                for (int i = 0; i < na; ++i)
                    check(cudaMemcpyAsync(head_rows.as<float>() + size_t(i) * D, h_in + size_t(active[i]) * D, D * 4,
                                          cudaMemcpyDeviceToDevice), "pack h");
                hin_use = head_rows.as<float>();
            }
            for (int i = 0; i < na; ++i) {
                const int j = active[i];
                toks[i] = cur_tok[j]; poss[i] = cur_pos[j] + step; lids[i] = lane_ids[j];
                const Sampler& s = drafters[j]->sampler;
                margins[i] = (!s.active() && draft_min > 0.f && step + 1 < want[j]) ? (s.penalty() + 6.f) : row_margin(s);
            }
            const int io_mode = (hin_use == head_rows.as<float>() ? 2 : (hin_use == mtp_h0.as<float>() ? 0 : 1)) + (h_out == mtp_h0.as<float>() ? 4 : 0);
            std::vector<float> hthresh;
            run_mtp_step(hin_use, h_out, io_mode, toks.data(), poss.data(), lids.data(), margins, na, hthresh);
            const Q8 q = qa_view(D);
            bool need_full = false;
            std::vector<bool> okv(na, false);
            std::vector<Scored> c;
            for (int i = 0; i < na; ++i) {
                const int j = active[i];
                Job& job = *drafters[j];
                Sampler& s = job.sampler;
                if (s.forced()) { want[j] = step; okv[i] = true; continue; }
                if (row_candidates(i, s, hthresh[i], dhead.n, c)) {
                    int tok; float conf = 1.f;
                    if (s.active()) {
                        job.proposals.sampled[step] = true;
                        tok = s.propose(c, job.proposals.probs[step]);
                        job.proposals.tokens[step] = c;
                        for (size_t q = 0; q < c.size(); ++q) if (c[q].id == tok) { conf = float(job.proposals.probs[step][q]); break; }
                    } else {
                        job.proposals.sampled[step] = false;
                        float top_s = -INFINITY;
                        for (const auto& e : c) top_s = std::max(top_s, e.score);
                        double zsum = 0.0;
                        for (const auto& e : c) zsum += std::exp(double(e.score - top_s));
                        conf = zsum > 0.0 ? float(1.0 / zsum) : 1.f;
                        s.distribution(c, job.proposals.probs[step]);
                        tok = c.front().id;
                    }
                    job.proposals.ids[step] = tok;
                    job.proposals.n = step + 1;
                    cur_tok[j] = tok;
                    s.hold(tok);
                    if (tok == EOS || (draft_min > 0.f && conf < draft_min)) want[j] = step + 1;
                    okv[i] = true;
                } else need_full = true;
            }
            if (need_full) {
                run_head_full(dhead, q, na);
                std::vector<float> row(dhead.n);
                for (int i = 0; i < na; ++i) {
                    if (okv[i]) continue;
                    const int j = active[i];
                    Job& job = *drafters[j];
                    Sampler& s = job.sampler;
                    check(cudaMemcpy(row.data(), guess.as<float>() + size_t(i) * dhead.n, dhead.n * 4, cudaMemcpyDeviceToHost), "draft full");
                    s.penalize(row.data(), dhead.n);
                    c.resize(dhead.n);
                    for (int t = 0; t < dhead.n; ++t) c[t] = {row[t], t};
                    int tok;
                    if (s.active()) {
                        job.proposals.sampled[step] = true;
                        tok = s.propose(c, job.proposals.probs[step]);
                        job.proposals.tokens[step] = c;
                    } else {
                        job.proposals.sampled[step] = false;
                        s.distribution(c, job.proposals.probs[step]);
                        tok = c.front().id;
                    }
                    job.proposals.ids[step] = tok;
                    job.proposals.n = step + 1;
                    cur_tok[j] = tok;
                    s.hold(tok);
                    if (tok == EOS) want[j] = step + 1;
                }
            }
            // Scatter h_out back to h_in slots if na < J, else swap pointers.
            if (na < J) {
                for (int i = 0; i < na; ++i)
                    check(cudaMemcpyAsync(h_in + size_t(active[i]) * D, h_out + size_t(i) * D, D * 4,
                                          cudaMemcpyDeviceToDevice), "unpack h");
            } else std::swap(h_in, h_out);
        }
        // Release draft holds on every sampler before verification!
        for (int j = 0; j < J; ++j) {
            Job& job = *drafters[j];
            for (int k = 0; k < job.proposals.n; ++k) job.sampler.release(job.proposals.ids[k]);
            job.sampler.restore(marks[j]);
        }
    }

public:
    std::map<std::string, std::unique_ptr<Conversation>> conversations;
    std::ofstream* dump = nullptr;
    bool quiet = false;

    std::unique_ptr<vision::Tower> tower;
    void picture(const std::string& name, int nx, int ny) {
        if (!tower) throw Refused("no projector");
        const auto file = vision::path(name, nx, ny);
        std::vector<unsigned char> pixels(nx*ny*28*28*3);
        std::ifstream input(file+".rgb", std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(pixels.data()), pixels.size())) throw Refused("missing pixels");
        const auto rows = tower->encode(big_work, nx, ny, pixels);
        std::ofstream out(file, std::ios::binary);
        out.write(reinterpret_cast<const char*>(rows.data()), rows.size()*sizeof(float));
        out.close();
        if (!out) throw Refused("picture write");
    }
    Engine(Model& m, int pool, int lane_count, int drafts = MAX_DRAFTS) : M(m), max_drafts(std::min(drafts, MAX_DRAFTS)) {
        blas_check(cublasCreate(&blas), "cublasCreate");
        blas_check(cublasSetStream(blas, cudaStreamPerThread), "cublasSetStream");
        if (const char* path = std::getenv("BJN_NC_PROJECTOR")) tower = std::make_unique<vision::Tower>(path, blas);
        if (const char* v = std::getenv("BJN_NC_DRAFT_MIN")) draft_min = std::atof(v);
        if (std::getenv("BJN_NC_NO_GRAPH")) use_graphs = false;
        cudaFuncSetAttribute(gdp_recur, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
        cudaFuncSetAttribute(expert_iq3_tc<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
        cudaFuncSetAttribute(expert_iq3_tc<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
        cudaFuncSetAttribute(attend_prefill, cudaFuncAttributePreferredSharedMemoryCarveout, 66);
        context_cap = std::min(pool, 1 << 20);
        pages_total = (pool + PAGE - 1) / PAGE;
        pool_cells = pages_total * PAGE;
        // Allocate indexer keys in VRAM (always resident for every page in the pool).
        idx_mem.allocate(size_t(pool_cells) * (ID + 4) * DSA_LAYERS);
        {
            uint8_t* at = idx_mem.as<uint8_t>();
            for (auto& k : kv) {
                const size_t n = pool_cells;
                k.ic = reinterpret_cast<int8_t*>(at); at += n * ID;
                k.is = reinterpret_cast<float*>(at); at += n * 4;
            }
        }
        if (M.mtp.present) {
            const size_t n = size_t(lane_count) * MTP_WIN;
            mtp_kv_mem.allocate(n * 2 * (KV_CODES + 16));
            uint8_t* p = mtp_kv_mem.as<uint8_t>();
            mtp_kv.kc = p; p += n * KV_CODES;
            mtp_kv.vc = p; p += n * KV_CODES;
            mtp_kv.ks = reinterpret_cast<__half*>(p); p += n * 16;
            mtp_kv.vs = reinterpret_cast<__half*>(p);
        }
        for (int p = pages_total; p--;) free_pages.push_back(p);
        for (int i = 0; i < lane_count; ++i) {
            lanes.emplace_back(new Lane);
            lanes.back()->state.allocate(LANE_STATE * 4);
            lanes.back()->table.allocate(size_t(context_cap / PAGE + 1) * 4);
            lanes.back()->kv_table.allocate(size_t(context_cap / PAGE + 1) * 4);
            lanes.back()->last_h.allocate(D * 4);
            lanes.back()->mtp_pages.allocate((MTP_WIN / PAGE) * 4);
            std::vector<int> mp(MTP_WIN / PAGE);
            for (int k = 0; k < MTP_WIN / PAGE; ++k) mp[k] = i * (MTP_WIN / PAGE) + k;
            check(cudaMemcpy(lanes.back()->mtp_pages.p, mp.data(), mp.size() * 4, cudaMemcpyHostToDevice), "mtp pages");
        }
        const size_t B = BLOCK_ROWS;
        const size_t base_acts = B * (3 * D + 3 * D + 3 * D) * 4 + 4096;
        const size_t gdp_need = B * (PROJ + QKV + 96 + 2 * GH * GV) * 4 + B * (D + GH * GV) * 2 + (size_t(GKK) + GH * GV) * D * 2 + 65536;
        const size_t dsa_need = B * (2 * AH * AD + KVI + D + IH * ID) * 4 + B * sizeof(IndexQuery) + std::max(size_t(ATTN_ROWS) * (context_cap + TOPK + AH * TC_TILES * PART), size_t(32) * AH * TC_TILES * PART) * 4 + B * AH * AD * 2 + size_t(AH * AD) * D * 2 + 65536;
        const size_t dense_need = B * DENSE * 4 + B * DENSE * 2 + size_t(DENSE) * D * 2 + 65536;
        const size_t moe_need = size_t(PAIRS) * (EXPERT + EXPERT / 8 + LATENT * 4 + 8) + B * (N_EXPERT + 3 * LATENT + D + EXPERT) * 4 + B * EXPERT * 2 + size_t(EXPERT) * D * 2 + 65536;
        const size_t prompt_need = base_acts + std::max({gdp_need, dsa_need, dense_need, moe_need});
        // Decode needs rollback banks for up to STEP_ROWS/(1+MAX_DRAFTS) * MAX_DRAFTS snapshots + ~16 MiB activations.
        const size_t bank_need = (M.mtp.present && max_drafts > 0) ? (size_t(std::min(lane_count, 4)) * max_drafts * LANE_STATE * 4 + (48ull << 20)) : 0;
        big_work.allocate(std::max(prompt_need, bank_need));
        qa_codes.allocate(B * DENSE); qa_scales.allocate(B * (DENSE / 32) * 4);
        plan_b.allocate(sizeof(ExpertPlan)); runs_b.allocate(sizeof(ExpertRuns));
        reqs_d.allocate(B * sizeof(Req)); info_d.allocate(B * sizeof(RowInfo));
        dec_emb.allocate(size_t(STEP_ROWS) * D * 4);
        head_rows.allocate(size_t(STEP_ROWS) * D * 4); head_norm.allocate(size_t(STEP_ROWS) * D * 4);
        head_side_b.allocate(sizeof(HeadSide));
        guess.allocate(size_t(STEP_ROWS) * VOCAB * 4); upper.allocate(size_t(STEP_ROWS) * VOCAB * 4);
        best.allocate(STEP_ROWS * 4); bestv.allocate(STEP_ROWS * 4); best_exact.allocate(STEP_ROWS * 4);
        thresh.allocate(STEP_ROWS * 4); margin.allocate(STEP_ROWS * 4);
        cand.allocate(size_t(STEP_ROWS) * (2 + 2 * CAND) * 4); cand_h.allocate(size_t(STEP_ROWS) * (2 + 2 * CAND) * 4);
        mtp_h0.allocate(size_t(STEP_ROWS) * D * 4); mtp_h1.allocate(size_t(STEP_ROWS) * D * 4);
        mtp_pos_d.allocate(B * 4); mtp_lane_d.allocate(B * 4);
        emb_h.allocate(B * D * 4);
        seed_emb_h.allocate(size_t(STEP_ROWS) * D * 4);
        meta_h.allocate((sizeof(Req) + sizeof(RowInfo)) * B);
        // Size the hot VRAM KV arena after all fixed allocations; overflow pages stay in zero-copy mapped host RAM.
        const size_t per_page_kv = size_t(PAGE) * 2 * (KV_CODES + 16) * DSA_LAYERS;
        size_t free_b = 0, total_b = 0;
        check(cudaMemGetInfo(&free_b, &total_b), "memory info");
        if (const char* v = std::getenv("BJN_NC_KV_VRAM")) {
            const long long req = std::atoll(v);
            vram_kv_pages = int(std::clamp<long long>(req / PAGE, 0, pages_total));
        } else {
            const size_t full_need = size_t(pages_total) * per_page_kv;
            const size_t legacy_reserve = 256ull << 20;
            const size_t hybrid_reserve = 640ull << 20;
            if (full_need + legacy_reserve <= free_b) vram_kv_pages = pages_total;
            else if (free_b > hybrid_reserve) vram_kv_pages = std::min(pages_total, int((free_b - hybrid_reserve) / per_page_kv));
            else vram_kv_pages = 0;
        }
        vram_kv_cells = vram_kv_pages * PAGE;
        if (vram_kv_pages > 0) {
            kv_mem.allocate(size_t(vram_kv_cells) * 2 * (KV_CODES + 16) * DSA_LAYERS);
            uint8_t* at = kv_mem.as<uint8_t>();
            for (auto& k : kv) {
                const size_t n = vram_kv_cells;
                k.kc = at; at += n * KV_CODES;
                k.vc = at; at += n * KV_CODES;
                k.ks = reinterpret_cast<__half*>(at); at += n * 16;
                k.vs = reinterpret_cast<__half*>(at); at += n * 16;
            }
        }
        if (vram_kv_pages < pages_total) {
            cudaDeviceProp prop{};
            check(cudaGetDeviceProperties(&prop, 0), "device properties");
            if (!prop.canMapHostMemory) throw std::runtime_error("GPU cannot map host memory for tiered KV");
            host_kv_mem.allocate(size_t(pool_cells) * 2 * (KV_CODES + 16) * DSA_LAYERS);
            uint8_t* hd = host_kv_mem.as_dev<uint8_t>();
            uint8_t* hh = host_kv_mem.as_host<uint8_t>();
            for (int l = 0; l < DSA_LAYERS; ++l) {
                const size_t n = pool_cells;
                kv[l].h_kc = hd; kv_host[l].kc = hh; hd += n * KV_CODES; hh += n * KV_CODES;
                kv[l].h_vc = hd; kv_host[l].vc = hh; hd += n * KV_CODES; hh += n * KV_CODES;
                kv[l].h_ks = reinterpret_cast<__half*>(hd); kv_host[l].ks = reinterpret_cast<__half*>(hh); hd += n * 16; hh += n * 16;
                kv[l].h_vs = reinterpret_cast<__half*>(hd); kv_host[l].vs = reinterpret_cast<__half*>(hh); hd += n * 16; hh += n * 16;
            }
        }
        for (int p = vram_kv_pages; p--;) free_vram_kv.push_back(p);
        open_sessions();
        check(cudaMemGetInfo(&free_b, &total_b), "memory info");
        std::fprintf(stderr, "bjn-nc: pool %d cells (index %.2f GiB VRAM, kv %d/%d cells = %.2f GiB VRAM + %.2f GiB host), %d lanes, drafts=%d, work %.0f MiB, %.2f GiB free on the card\n",
                     pool_cells, idx_mem.bytes / 1073741824.0, vram_kv_cells, pool_cells,
                     kv_mem.bytes / 1073741824.0, host_kv_mem.bytes / 1073741824.0,
                     lane_count, M.mtp.present ? max_drafts : 0,
                     big_work.bytes / 1048576.0, free_b / 1073741824.0);
    }
    ~Engine() {
        close_sessions();
        cudaDeviceSynchronize();
        clear_graphs();
        if (blas) cublasDestroy(blas);
    }
    int context() const { return context_cap; }
    int lane_count() const { return int(lanes.size()); }

    static bool continues(size_t common, size_t prompt, size_t held) {
        return common >= 64 && 2 * common >= prompt && held - common <= std::max<size_t>(8192, common);
    }
    std::string owner_of(const std::vector<int>& prompt, int* widest) {
        std::string found; size_t most = 0; bool found_res = false; int found_vram_kv = -1; *widest = 0;
        for (const auto& [name, c] : conversations) {
            const auto& h = c->busy && c->asked ? *c->asked : c->history;
            const size_t n = std::min(prompt.size(), h.size());
            const size_t common = size_t(std::mismatch(prompt.begin(), prompt.begin() + n, h.begin()).first - prompt.begin());
            *widest = std::max(*widest, int(common));
            if (c->busy) {
                if (common >= 32768 && common + 64 >= h.size()) throw Busy("conversation busy");
                continue;
            }
            if (continues(common, prompt.size(), c->history.size())) {
                const bool res = !c->pages.empty();
                const bool better = common > most
                    || (common == most && ((res && !found_res) || (res == found_res && c->vram_kv_count > found_vram_kv)));
                if (better) { most = common; found = name; found_res = res; found_vram_kv = c->vram_kv_count; }
            }
        }
        for (const auto& [name, held] : saved) {
            if (conversations.count(name)) continue;
            const size_t n = std::min(prompt.size(), held.size());
            const size_t common = size_t(std::mismatch(prompt.begin(), prompt.begin() + n, held.begin()).first - prompt.begin());
            *widest = std::max(*widest, int(common));
            if (common > most && continues(common, prompt.size(), held.size())) { most = common; found = name; }
        }
        return found;
    }
    int auto_counter = 0;
    void admit(Job& j) {
        const auto start = Clock::now();
        std::string name = j.name;
        bool fresh = false;
        if (j.routed) {
            name = owner_of(j.prompt, &j.elsewhere);
            if (name.empty()) {
                for (int n = auto_counter + 1;; ++n) {
                    const std::string cand_name = "auto" + std::to_string(n);
                    if (!conversations.count(cand_name) && !saved.count(cand_name)) { name = cand_name; break; }
                }
                fresh = true;
            } else j.elsewhere = 0;
        }
        const char* origin = "vram";
        auto it = conversations.find(name);
        const bool created = it == conversations.end();
        if (created) {
            auto ptr = std::make_unique<Conversation>(); ptr->name = name;
            origin = restore(*ptr) ? "disk" : "new";
            it = conversations.emplace(name, std::move(ptr)).first;
        }
        Conversation& c = *it->second;
        const bool was_out = c.pages.empty();
        if (!created && was_out) origin = "ram";
        try {
            if (c.busy) throw Busy("conversation busy");
            if (c.writer.joinable()) { c.writer.join(); c.written = 0; }
            if (int(j.prompt.size()) > context_cap) throw Refused("request larger than the context");
            if (c.lane < 0 && !lane_available()) throw Busy("every lane is in use");
            const int need_cells = std::min(context_cap, std::max(int(j.prompt.size()), int(c.history.size())) + headroom);
            j.need_pages = pages_for(need_cells);
            if (!take_pages(c, need_cells)) throw NoRoom("context pool in use");
            if (was_out) {
                if (!c.history.empty()) transfer(c, 0, int(c.history.size()), false);
            } else {
                promote_kv(c);
            }
            enter(c);
        } catch (...) {
            if (created) forget(c);
            throw;
        }
        if (was_out || origin[0] != 'v') {
            drain();
            std::cerr << "session name=" << name << " origin=" << origin << " lane=" << c.lane
                      << " pages=" << c.pages.size() << " kv_vram=" << c.vram_kv_count
                      << " ids=" << c.history.size() << " ms=" << 1e3 * seconds_since(start) << '\n';
        }
        if (fresh) ++auto_counter;
        j.name = name; j.conv = &c;
        c.busy = true; c.asked = &j.prompt; c.used = Clock::now();
        j.blocked = false; j.since = Clock::now();
        j.queued_ms = 1e3 * std::chrono::duration<double>(j.since - j.arrived).count();
    }
    bool emit(Job& j, int id) {
        if (!quiet) std::cout << j.tag << "TOKEN " << id << '\n';
        ++j.count; j.sampler.emitted(id); j.out.push_back(id);
        return j.count >= j.limit || id == EOS;
    }
    void read(Job& j, int piece) {
        Conversation& c = *j.conv;
        if (j.phase == Job::Fresh) {
            for (auto it = j.prompt.rbegin(); it != j.prompt.rend(); ++it)
                if (*it == THINK || *it == END_THINK) { j.sampler.reasoning = *it == THINK; break; }
            j.reused = j.read_at = locate(j);
            j.read_end = int(j.prompt.size()) - 1;
            j.phase = Job::Read;
        }
        if (j.read_at < j.read_end) {
            int rows = std::min({piece, BLOCK_ROWS, j.read_end - j.read_at});
            if (j.mark > j.read_at) rows = std::min(rows, j.mark - j.read_at);
            Launch L;
            L.add(req_of(c, rows), j.prompt.data() + j.read_at);
            // Seed MTP ring KV only for the last MTP_WIN positions of the prompt.
            int seed_from = -1;
            const int* seed_next = nullptr;
            if (M.mtp.present && max_drafts > 0 && j.speculative && j.read_at + rows > j.read_end - MTP_WIN) {
                seed_from = std::max(0, j.read_end - MTP_WIN - j.read_at);
                seed_next = j.prompt.data() + j.read_at + seed_from + 1;
            }
            forward_prompt(L, j.pictures, seed_from, seed_next, c.lane);
            c.history.insert(c.history.end(), j.prompt.begin() + j.read_at, j.prompt.begin() + j.read_at + rows);
            const int before = j.read_at;
            j.read_at += rows;
            if (j.read_at / milestone_ids != before / milestone_ids) checkpoint(c, true);
            if (j.read_at == j.mark) checkpoint(c, false);
            if (c.mirrored < int(c.history.size())) { transfer(c, c.mirrored, int(c.history.size()), true); c.mirrored = int(c.history.size()); }
            if (j.read_at < j.read_end) return;
        }
        checkpoint(c, false);
        j.next = j.prompt.back();
        j.phase = Job::Decode;
    }

    std::vector<Job*> in_step;
    void decode(const std::vector<Job*>& jobs) {
        std::vector<Job*> ready;
        for (Job* j : jobs) {
            Conversation& c = *j->conv;
            if (!take_pages(c, int(c.history.size()) + 1 + max_drafts + headroom / 4) && !take_pages(c, int(c.history.size()) + 1)) {
                suspend(*j);
                continue;
            }
            if (int(c.history.size()) + 1 > context_cap) { j->done = true; continue; }
            ready.push_back(j);
        }
        const int max_per_batch = std::max(1, STEP_ROWS / (1 + (M.mtp.present ? max_drafts : 0)));
        for (size_t first = 0; first < ready.size(); first += max_per_batch) {
            const std::vector<Job*> part(ready.begin() + first, ready.begin() + std::min(ready.size(), first + max_per_batch));
            in_step = part;
            // 1. Draft for every job that can use MTP.
            std::vector<Job*> drafters;
            for (Job* j : part) {
                j->proposals.n = 0;
                if (j->speculative && M.mtp.present && max_drafts > 0 && !dump && lanes[j->conv->lane]->has_h)
                    drafters.push_back(j);
            }
            if (!drafters.empty()) draft_batch(drafters);

            // 2. Pack all anchor + draft rows into one main-model launch, reserving rollback banks at the END of big_work.
            Launch L;
            size_t bank_offset = 0;
            std::vector<int> job_first(part.size()), job_rows(part.size());
            std::vector<float*> job_bank(part.size(), nullptr);
            for (size_t idx = 0; idx < part.size(); ++idx) {
                Job& j = *part[idx];
                const int nd = j.proposals.n;
                int toks[1 + MAX_DRAFTS] = {j.next};
                for (int k = 0; k < nd; ++k) toks[1 + k] = j.proposals.ids[k];
                float* bank = nullptr;
                if (nd > 0) {
                    bank_offset += size_t(nd) * LANE_STATE * 4;
                    bank = reinterpret_cast<float*>(big_work.as<uint8_t>() + big_work.bytes - bank_offset);
                }
                job_bank[idx] = bank;
                Req q = req_of(*j.conv, 1 + nd, bank);
                q.first = int(L.tokens.size());
                job_first[idx] = q.first; job_rows[idx] = q.rows;
                for (int r = 0; r < q.rows; ++r) L.out.push_back(q.first + r);
                L.add(q, toks);
            }
            const int total_rows = int(L.tokens.size());
            const int bank_slots = int(bank_offset / (LANE_STATE * 4));
            std::vector<float> hthresh;
            bool dumped = false;
            if (dump) {
                forward_decode(L, bank_slots, nullptr, hthresh);
                const Q8 qh = quantize(head_norm.as<float>(), D, D, total_rows);
                run_head_full(M.head, qh, total_rows);
                std::vector<float> row(VOCAB);
                for (int r = 0; r < total_rows; ++r) {
                    check(cudaMemcpy(row.data(), guess.as<float>() + size_t(r) * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost), "dump");
                    dump->write(reinterpret_cast<const char*>(row.data()), VOCAB * 4);
                }
                dumped = true;
            } else {
                std::vector<float> margins(total_rows);
                for (size_t idx = 0; idx < part.size(); ++idx) {
                    const float mg = row_margin(part[idx]->sampler);
                    for (int r = 0; r < job_rows[idx]; ++r) margins[job_first[idx] + r] = mg;
                }
                forward_decode(L, bank_slots, &margins, hthresh);
            }
            const Q8 qh = qa_view(D);

            // 4. Verify drafts, rollback GDP state, emit tokens, and queue MTP KV re-seeds.
            bool ran_full = dumped;
            std::vector<float> full_row;
            std::vector<int> seed_rows, seed_toks, seed_pos, seed_lanes;
            std::vector<Scored> c;
            for (size_t idx = 0; idx < part.size(); ++idx) {
                Job& j = *part[idx];
                Conversation& conv = *j.conv;
                Lane& lane = *lanes[conv.lane];
                Sampler& s = j.sampler;
                const Proposals& p = j.proposals;
                const int nd = p.n;
                const Sampler::Mark mark = s.mark();
                int held = 0, kept = 1, final_tok = EOS;
                for (int k = 0; k <= nd; ++k) {
                    const int row = job_first[idx] + k;
                    int tok = 0;
                    if (s.forced()) {
                        tok = s.force();
                    } else {
                        bool ok = !dumped && row_candidates(row, s, hthresh[row], VOCAB, c);
                        if (!ok) {
                            if (!ran_full) { run_head_full(M.head, qh, total_rows); ran_full = true; }
                            full_row.resize(VOCAB);
                            check(cudaMemcpy(full_row.data(), guess.as<float>() + size_t(row) * VOCAB, VOCAB * 4, cudaMemcpyDeviceToHost), "full row");
                            s.penalize(full_row.data(), VOCAB);
                            c.resize(VOCAB);
                            for (int t = 0; t < VOCAB; ++t) c[t] = {full_row[t], t};
                            if (!dumped) ++s.wide;
                        }
                        if (k < nd && p.sampled[k]) tok = s.verify(c, p.ids[k], p.tokens[k], p.probs[k]);
                        else tok = s.draw(c);
                    }
                    if (k < nd && tok == p.ids[k] && tok != EOS && j.count + k + 1 < j.limit) {
                        ++kept;
                        s.hold(tok); ++held;
                    } else {
                        final_tok = tok;
                        break;
                    }
                }
                for (int k = 0; k < held; ++k) s.release(p.ids[k]);
                s.restore(mark);
                // Rollback GDP state if fewer than all rows were kept.
                if (kept < job_rows[idx])
                    check(cudaMemcpyAsync(lane.state.p, job_bank[idx] + size_t(kept - 1) * LANE_STATE,
                                          LANE_STATE * 4, cudaMemcpyDeviceToDevice), "rollback gdp");
                const int pos_before = int(conv.history.size());
                conv.history.push_back(j.next);
                for (int k = 1; k < kept; ++k) conv.history.push_back(p.ids[k - 1]);
                check(cudaMemcpyAsync(lane.last_h.p, head_norm.as<float>() + size_t(job_first[idx] + kept - 1) * D,
                                      D * 4, cudaMemcpyDeviceToDevice), "save last_h");
                lane.has_h = true;
                if (nd) { ++j.attempts; j.drafted += nd; j.kept_drafts += kept - 1; }
                // Queue MTP KV re-seeds with the main model's true hidden states for the accepted drafts.
                if (M.mtp.present && kept > 1) {
                    for (int k = 1; k < kept; ++k) {
                        seed_rows.push_back(job_first[idx] + k - 1);
                        seed_toks.push_back(p.ids[k - 1]);
                        seed_pos.push_back(pos_before + k - 1);
                        seed_lanes.push_back(conv.lane);
                    }
                }
                if (j.first_ms < 0) j.first_ms = 1e3 * seconds_since(j.arrived);
                bool done = false;
                for (int k = 1; k < kept; ++k) done = emit(j, p.ids[k - 1]) || done;
                j.next = final_tok;
                j.done = emit(j, j.next) || done || j.done;
            }
            if (!seed_rows.empty()) {
                const int sn = int(seed_rows.size());
                for (int i = 0; i < sn; ++i)
                    check(cudaMemcpyAsync(head_rows.as<float>() + size_t(i) * D, head_norm.as<float>() + size_t(seed_rows[i]) * D,
                                          D * 4, cudaMemcpyDeviceToDevice), "reseed h");
                mtp_seed(head_rows.as<float>(), seed_toks.data(), seed_pos.data(), seed_lanes.data(), sn, Scratch(big_work), nullptr, true);
            }
            std::cout.flush();
            in_step.clear();
        }
    }
    void finish(Job& j) {
        if (!j.conv) return;
        Conversation& c = *j.conv;
        c.busy = false; c.asked = nullptr; c.used = Clock::now();
        const size_t keep = (c.history.size() + PAGE - 1) / PAGE;
        while (c.pages.size() > keep) {
            free_pages.push_back(c.pages.back()); c.pages.pop_back();
            if (c.kv_pages.back() >= 0) { free_vram_kv.push_back(c.kv_pages.back()); --c.vram_kv_count; }
            c.kv_pages.pop_back();
        }
        if (c.lane >= 0) lanes[c.lane]->synced = std::min(lanes[c.lane]->synced, int(c.pages.size()));
    }
    void abandon(Job& j) {
        if (!j.conv) return;
        j.conv->busy = false;
        forget(*j.conv);
        j.conv = nullptr;
    }

};

struct Lines {
    std::string buffer; bool closed = false;
    bool take(std::string& line) {
        const auto end = buffer.find('\n');
        if (end != std::string::npos) { line.assign(buffer, 0, end); buffer.erase(0, end + 1); return true; }
        if (closed && !buffer.empty()) { line.swap(buffer); buffer.clear(); return true; }
        return false;
    }
    bool fill(int timeout) {
        if (closed) return false;
        pollfd wait{0, POLLIN, 0};
        const int ready = ::poll(&wait, 1, timeout);
        if (ready <= 0) { if (ready < 0 && errno != EINTR) closed = true; return false; }
        char chunk[1 << 16];
        const ssize_t n = ::read(0, chunk, sizeof chunk);
        if (n > 0) { buffer.append(chunk, size_t(n)); return true; }
        if (n == 0 || errno != EINTR) closed = true;
        return false;
    }
    bool next(std::string& line, int timeout) {
        if (take(line)) return true;
        while (fill(timeout)) { timeout = 0; if (take(line)) return true; }
        return take(line);
    }
    bool finished() const { return closed && buffer.empty(); }
};

int parse_int(const std::string& text) {
    size_t end = 0; const int n = std::stoi(text, &end);
    if (end != text.size()) throw std::invalid_argument("invalid integer");
    return n;
}
std::unique_ptr<Job> parse_request(std::string line, int cap) {
    auto job = std::make_unique<Job>();
    std::string name = "default";
    bool routed = false;
    if (line.rfind("S ", 0) == 0 || line.rfind("R ", 0) == 0) {
        routed = line[0] == 'R';
        const auto cut = line.find(' ', 2);
        name = line.substr(2, cut == std::string::npos ? cut : cut - 2);
        line.erase(0, cut == std::string::npos ? line.size() : cut + 1);
        if (name.empty() || name.size() > 64 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
            throw Refused("invalid conversation name");
        if (!routed && name.rfind("auto", 0) == 0) throw Refused("names starting with auto are reserved");
        job->tag = "@" + name + " ";
    }
    std::istringstream in(line);
    std::string op, t;
    int limit = 0;
    if (!(in >> op >> limit) || (op != "GEN" && op != "SPEC") || limit < 1 || limit > cap) throw Refused("invalid request");
    bool valid = true;
    auto& s = job->sampler;
    while (in >> t) {
        if (t.size() > 2 && t[1] == '=' && job->prompt.empty()) {
            try {
                size_t end = 0; const std::string v = t.substr(2);
                if (t[0] == 't') { s.temperature = std::stof(v, &end); valid &= s.temperature >= 0 && s.temperature <= 4; }
                else if (t[0] == 'p') { s.top_p = std::stof(v, &end); valid &= s.top_p > 0 && s.top_p <= 1; }
                else if (t[0] == 'm') { s.min_p = std::stof(v, &end); valid &= s.min_p >= 0 && s.min_p < 1; }
                else if (t[0] == 'k') { s.top_k = std::stoi(v, &end); valid &= s.top_k >= 0 && s.top_k <= VOCAB; }
                else if (t[0] == 's') { s.state = std::stoull(v, &end); }
                else if (t[0] == 'r') { s.presence = std::stof(v, &end); valid &= s.presence >= 0 && s.presence <= 2; }
                else if (t[0] == 'l') { s.loop_penalty = std::stof(v, &end); valid &= s.loop_penalty >= 0 && s.loop_penalty <= 2; }
                else valid = false;
                valid &= end == v.size();
            } catch (const std::exception&) { valid = false; }
            continue;
        }
        if (t[0] == '@') {
            std::replace(t.begin(), t.end(), ':', ' ');
            std::istringstream ref(t.substr(1));
            std::string key, extra;
            int nx, ny;
            if (!(ref >> key >> nx >> ny) || ref >> extra) throw Refused("picture reference");
            const int pos = int(job->prompt.size());
            auto pic = std::make_unique<vision::Picture>(pos, key, nx, ny);
            if (pic->end() > cap-limit) throw Refused("picture exceeds context");
            // Negative IDs exist only in the history. Include the separator positions in
            // the digest, so even a one-cell picture contributes 60 bits of identity.
            for (int i = 0; i < (nx+1)*ny; ++i) {
                auto bits = std::stoul(key.substr((i%5)*8, 8), nullptr, 16);
                job->prompt.push_back(-1-int(bits & 0x7fffffff));
            }
            job->pictures.emplace(pos, std::move(pic));
            continue;
        }
        try { const int id = parse_int(t); valid &= id >= 0 && id < VOCAB; job->prompt.push_back(id); }
        catch (const std::exception&) { valid = false; }
    }
    if (!valid || job->prompt.empty() || job->prompt.back() < 0 || job->prompt.size() > size_t(cap - limit + 1)) throw Refused("prompt or context");
    job->id = name; job->routed = routed; job->name = routed ? std::string() : name;
    job->limit = limit; job->speculative = op == "SPEC";
    return job;
}
}  // namespace nc

static volatile std::sig_atomic_t stop_requested = 0;
static void request_stop(int) { stop_requested = 1; }

int main(int argc, char** argv) try {
    using namespace nc;
    std::signal(SIGTERM, request_stop); std::signal(SIGINT, request_stop); std::signal(SIGPIPE, SIG_IGN);
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    if (argc < 3) {
        std::fprintf(stderr, "usage: bjn-nc MODEL-00001-of-0000N.gguf POOL [--ids 1,2,3 [-n N] [--copies C] [--drafts D] [--dump F]]\n");
        return 2;
    }
    const int pool = parse_int(argv[2]);
    std::string ids_text, dump_path;
    int n_predict = 16, copies = 1, drafts = std::getenv("BJN_NC_DRAFTS") ? std::atoi(std::getenv("BJN_NC_DRAFTS")) : 2;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return std::string(argv[++i]); };
        if (a == "--ids") ids_text = next();
        else if (a == "-n") n_predict = parse_int(next());
        else if (a == "--copies") copies = parse_int(next());
        else if (a == "--drafts") drafts = parse_int(next());
        else if (a == "--dump") dump_path = next();
        else throw std::runtime_error("unknown option " + a);
    }
    const int lane_count = std::getenv("BJN_NC_LANES") ? std::atoi(std::getenv("BJN_NC_LANES")) : 4;
    const auto t0 = Clock::now();
    Model model(argv[1], drafts > 0);
    Engine engine(model, pool, std::max(lane_count, copies), drafts);
    std::fprintf(stderr, "bjn-nc: ready in %.1f s\n", seconds_since(t0));
    std::deque<std::unique_ptr<Job>> waiting;
    std::vector<std::unique_ptr<Job>> running;
    bool quitting = false;
    const bool test = !ids_text.empty();
    std::ofstream dump;
    if (test) {
        std::vector<int> prompt;
        std::stringstream ss(ids_text); std::string t;
        while (std::getline(ss, t, ',')) if (!t.empty()) prompt.push_back(parse_int(t));
        if (prompt.empty()) throw std::runtime_error("--ids is empty");
        if (!dump_path.empty()) {
            dump.open(dump_path, std::ios::binary);
            const uint32_t head[2] = {VOCAB, 0};
            dump.write(reinterpret_cast<const char*>(head), 8);
            engine.dump = &dump;
        }
        engine.quiet = true;
        for (int c = 0; c < copies; ++c) {
            auto job = std::make_unique<Job>();
            job->prompt = prompt; job->limit = n_predict; job->speculative = drafts > 0;
            job->name = job->id = "test" + std::to_string(c); job->tag = "@" + job->name + " ";
            waiting.push_back(std::move(job));
        }
        quitting = true;
    } else std::cout << "READY bjn-nc context=" << pool << std::endl;
    Lines input;
    const bool ledger = std::getenv("BJN_NC_LEDGER") != nullptr;
    auto request = [&](const std::string& line) {
        std::string tag;
        try {
            if (line == "QUIT") { quitting = true; return; }
            if (line.rfind("V ", 0) == 0) {
                std::istringstream in(line.substr(2));
                std::string key;
                int nx, ny;
                tag = "@vision ";
                if (!(in >> key >> nx >> ny)) throw Refused("invalid image header");
                try {
                    engine.picture(key, nx, ny);
                } catch (const Refused& r) {
                    std::cerr << "vision refused name=" << key << " nx=" << nx << " ny=" << ny
                              << " what=" << r.what() << '\n';
                    throw;
                }
                std::cout << tag << "OK " << nx << ' ' << ny << std::endl;
                return;
            }
            if (line == "SESSIONS") { const int n = engine.report(std::cout); std::cout << "DONE " << n << std::endl; return; }
            if (line.rfind("CANCEL ", 0) == 0) {
                const std::string target = line.substr(7);
                int found = 0;
                for (auto& job : running) if (job->id == target) { job->cancelled = true; ++found; }
                for (auto it = waiting.begin(); it != waiting.end();) {
                    if ((*it)->id == target) { std::cout << (*it)->tag << "DONE 0" << std::endl; it = waiting.erase(it); ++found; }
                    else ++it;
                }
                std::cout << "DONE " << found << std::endl;
                return;
            }
            if (line.rfind("PARK ", 0) == 0) { const double ms = engine.park_now(line.substr(5)); std::cout << "PARKED " << ms << "\nDONE 1" << std::endl; return; }
            if (line.rfind("SPILL ", 0) == 0) { const auto r = engine.spill_now(line.substr(6)); std::cout << "SAVED " << r.first << ' ' << r.second << "\nDONE 1" << std::endl; return; }
            if (line.rfind("DROP ", 0) == 0) { engine.drop(line.substr(5)); std::cout << "DONE 1" << std::endl; return; }
            if (line.rfind("S ", 0) == 0 || line.rfind("R ", 0) == 0) {
                const auto cut = line.find(' ', 2);
                tag = "@" + line.substr(2, cut == std::string::npos ? cut : cut - 2) + " ";
            }
            waiting.push_back(parse_request(line, engine.context()));
        } catch (const Refused& r) { std::cout << tag << "ERR " << r.what() << std::endl; }
          catch (const Busy& b) { std::cout << tag << "ERR " << b.what() << std::endl; }
    };
    auto active_count = [&] {
        int n = 0;
        for (auto& job : running) n += !job->suspended;
        return n;
    };
    auto place = [&](Job* first) {
        std::vector<Job*> order;
        for (auto& job : running) if (job->suspended && !job->cancelled) order.push_back(job.get());
        for (auto& job : waiting) order.push_back(job.get());
        std::stable_sort(order.begin(), order.end(), [&](const Job* a, const Job* b) {
            return (a == first) != (b == first) ? a == first : a->since < b->since;
        });
        for (Job* job : order) {
            if (active_count() >= engine.lane_count()) break;
            if (job->suspended) { engine.readmit(*job); continue; }
            const auto it = std::find_if(waiting.begin(), waiting.end(), [&](const auto& w) { return w.get() == job; });
            try {
                engine.admit(**it);
                running.push_back(std::move(*it));
                waiting.erase(it);
            } catch (const NoRoom&) { (*it)->blocked = true; }
              catch (const Busy&) { (*it)->blocked = false; }
              catch (const Refused& r) { std::cout << (*it)->tag << "ERR " << r.what() << std::endl; waiting.erase(it); }
        }
    };
    const double turn_s = std::getenv("BJN_NC_TURN_SECONDS") ? std::atof(std::getenv("BJN_NC_TURN_SECONDS")) : 10.0;
    auto start_jobs = [&] {
        place(nullptr);
        Job* head = nullptr;
        auto longer = [&](Job* job) { if (!head || job->since < head->since) head = job; };
        for (auto& job : running) if (job->suspended && !job->cancelled) longer(job.get());
        for (auto& job : waiting) if (job->blocked) longer(job.get());
        if (!head || seconds_since(head->since) < turn_s) return;
        std::vector<Job*> admitted;
        for (auto& job : running) if (!job->cancelled) admitted.push_back(job.get());
        if (engine.make_room(*head, admitted, turn_s)) place(head);
    };
    auto placed = Clock::now(), kept_at = Clock::now();
    bool changed = true;
    size_t read_rr = 0;
    auto failed = [&](Job& job, const std::exception& e) {
        if (cudaDeviceSynchronize() != cudaSuccess) throw;
        std::cerr << "request failed name=" << job.name << " what=" << e.what() << '\n';
        std::cout << job.tag << "ERR internal" << std::endl;
        engine.abandon(job);
    };
    for (;;) {
        if (stop_requested && !quitting) {
            quitting = true;
            for (auto& job : running) job->cancelled = true;
            for (auto& job : waiting) std::cout << job->tag << "DONE 0" << std::endl;
            waiting.clear();
        }
        if (!test && !quitting) {
            std::string line;
            const bool quiet = running.empty() && waiting.empty();
            if (input.next(line, quiet ? 500 : 0)) { request(line); changed = true; }
            else if (input.finished()) quitting = true;
            else if (quiet) engine.idle(true);
            if (!quiet && seconds_since(kept_at) > 2.0) { engine.idle(false); kept_at = Clock::now(); }
        }
        bool pending = !waiting.empty();
        for (auto& job : running) pending = pending || job->suspended;
        if (pending && (changed || running.empty() || seconds_since(placed) > 0.25)) {
            try { start_jobs(); }
            catch (const std::exception& e) {
                if (cudaDeviceSynchronize() != cudaSuccess) throw;
                std::cerr << "placement failed what=" << e.what() << '\n';
            }
            placed = Clock::now();
        }
        changed = false;
        if (running.empty()) {
            if (!waiting.empty()) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
            if (quitting) break;
            continue;
        }
        bool generating = false;
        for (auto& job : running) generating |= job->phase == Job::Decode && !job->cancelled && !job->done && !job->suspended;
        std::vector<Job*> readers, decoding, lost;
        for (auto& entry : running) {
            Job& job = *entry;
            if (job.cancelled || job.done || job.suspended) continue;
            if (job.phase == Job::Decode) decoding.push_back(&job);
            else readers.push_back(&job);
        }
        int reading = 0;
        bool reader_finished = false;
        const auto mix_start = Clock::now();
        if (!readers.empty()) {
            // While any request is generating, advance one reader (round-robin) by 512 tokens and interleave
            // a proportional decode time-slice so parallel TTFT stays fast while active generations keep streaming.
            const size_t count = generating ? 1 : readers.size();
            for (size_t k = 0; k < count; ++k) {
                Job& job = *readers[(read_rr + k) % readers.size()];
                ++reading;
                try {
                    engine.read(job, generating ? 512 : BLOCK_ROWS);
                    if (job.phase == Job::Decode) reader_finished = true;
                }
                catch (const std::exception& e) { failed(job, e); lost.push_back(&job); }
            }
            if (generating) read_rr = (read_rr + 1) % readers.size();
        }
        if (!decoding.empty()) {
            // When interleaved with an ongoing prompt chunk, budget ~0.70x the chunk's GPU time for decode steps
            // so parallel prefill keeps >55% of GPU time (~2x faster TTFT) while decode holds ~45% (~55-60 tok/s).
            double dec_budget = 0.0;
            Clock::time_point dec_clock;
            const int max_rounds = (reading && !reader_finished) ? 32 : 1;
            for (int dr = 0; dr < max_rounds; ++dr) {
                std::vector<Job*> live;
                for (Job* job : decoding) if (!job->cancelled && !job->done && !job->suspended) live.push_back(job);
                if (live.empty()) break;
                try { engine.decode(live); }
                catch (const std::exception& e) {
                    for (Job* job : engine.in_step) { failed(*job, e); lost.push_back(job); }
                    engine.in_step.clear();
                    break;
                }
                if (max_rounds == 1) break;
                if (dr == 0) {
                    // Round 0 synchronized the stream after the async prompt chunk, so elapsed ~= t_chunk + t_dec0.
                    const double chunk_s = std::clamp(seconds_since(mix_start) - 0.015, 0.03, 0.80);
                    dec_budget = 0.70 * chunk_s;
                    dec_clock = Clock::now();
                } else if (dr >= 2 && seconds_since(dec_clock) >= dec_budget) {
                    break;
                }
                if (dr + 1 < max_rounds && !test && !quitting) {
                    std::string line;
                    if (input.next(line, 0)) { request(line); changed = true; break; }
                }
            }
        }
        for (size_t k = 0; k < running.size();) {
            Job& job = *running[k];
            if (std::find(lost.begin(), lost.end(), &job) != lost.end()) { running.erase(running.begin() + k); changed = true; continue; }
            if (!job.cancelled && !job.done) { ++k; continue; }
            if (ledger || test)
                std::cerr << "ledger name=" << job.name << " prompt=" << job.prompt.size() << " reused=" << job.reused
                          << " elsewhere=" << job.elsewhere << " emitted=" << job.count << " attempts=" << job.attempts
                          << " drafted=" << job.drafted << " kept=" << job.kept_drafts << " first_ms=" << job.first_ms
                          << " total_ms=" << 1e3 * seconds_since(job.arrived) << " queued_ms=" << job.queued_ms
                          << " suspensions=" << job.suspensions << " wide_draws=" << job.sampler.wide << '\n';
            if (test) {
                std::printf("tokens:");
                for (int t : job.out) std::printf(" %d", t);
                std::printf("\n");
                std::fflush(stdout);
            }
            engine.finish(job);
            if (!test) std::cout << job.tag << "DONE " << job.count << std::endl;
            running.erase(running.begin() + k); changed = true;
        }
        if (decoding.empty() && !reading && !running.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!test && std::getenv("BJN_NC_SAVE_ON_EXIT")) {
        const auto began = Clock::now();
        const int n = engine.save_all();
        std::cerr << "saved on exit conversations=" << n << " s=" << seconds_since(began) << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "bjn-nc: " << e.what() << '\n';
    return 1;
}
