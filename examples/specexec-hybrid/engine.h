// SpecExec engine for hybrid Qwen3.5 models: everything but a program's main. The CLI
// (specexec-hybrid.cpp) and the server include it; it defines static functions and globals, so it
// is included by one translation unit per program.
#pragma once

// Greedy SpecExec for hybrid Qwen3.5 models (GatedDeltaNet + attention), with the target's own
// low-bit copy as the draft. Port of specexec-pytorch's specexec_hybrid.py.
//
// The program builds its own ggml graphs over the weights llama.cpp loads, and keeps its own
// memory: one attention KV cache and one committed recurrent state per layer, shared by both
// models (the draft drafts from the target's cache, as it was trained), plus a pool of draft
// node states. This sidesteps llama_batch/llama_memory, which split a token tree into one
// ubatch per branch on recurrent models.
//
// One step:
//   1. the draft runs the pending chain (the tokens accepted last step, ending in the target's
//      bonus token) from the committed state, then grows a tree best-first, a level of at most
//      `width` nodes per forward, each node starting from its parent's pooled state;
//   2. the target runs chain + tree in one forward, the tree in depth-first order through
//      ggml_gated_delta_net_tree, and commits the state after the chain;
//   3. the target's greedy choices are followed from the chain's end through the tree.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include <nlohmann/json.hpp>

#ifdef SPECEXEC_NVTX
#include <nvtx3/nvToolsExt.h>
#define NVTX_PUSH(s) nvtxRangePushA(s)
#define NVTX_POP()   nvtxRangePop()
#else
#define NVTX_PUSH(s)
#define NVTX_POP()
#endif

#include "llama-model.h"
#include "llama-adapter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <deque>
#include <map>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <set>
#include <numeric>
#include <memory>
#include <limits>
#include <regex>
#include <sstream>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------------------------
// model

struct hparams_t {
    int   n_embd, n_layer, n_head, n_head_kv, head_dim, n_rot, n_vocab;
    int   sections[4];
    int   rope_type, n_ctx_orig;
    float freq_base, freq_scale, eps;
    int   d_conv, d_inner, S, H_k, H_v, conv_ch;
    std::vector<bool> recr;
};

// A GGUF LoRA (llama.cpp's format: blk.N.name.weight.lora_a [in, rank], .lora_b [rank, out]),
// loaded so that the A matrices of the linears that share an input (attn_qkv + attn_gate, q/k/v,
// ffn_gate + ffn_up) are one tensor: one A product per group instead of one per linear, since at
// draft batch sizes each small product costs a kernel's latency, not its bytes. A group whose
// B matrices have one shape (ffn_gate + ffn_up) also keeps them as one [rank, out, members]
// tensor, for one batched B product. The scale
// alpha / rank is folded into B at load, which saves a kernel per linear; `type` (if not
// GGML_TYPE_COUNT) converts both matrices, because the stock kernels for a rank-wide q8_0 B
// (two blocks per row) are far from bandwidth-bound.
struct lora_t {
    struct ab_t { ggml_tensor * a = nullptr, * b = nullptr; };
    std::unordered_map<std::string, ab_t> ab;               // base weight name -> its A (maybe a view) and B
    std::unordered_map<std::string, ggml_tensor *> a_cat;   // first member of a group -> the group's A
    std::unordered_map<std::string, ggml_tensor *> b_stack; // first member of a group -> its stacked B, if any
    int   rank  = 0;
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    void load(const std::string & path, const llama_model & M, float user_scale, ggml_backend_buffer_type_t buft,
              ggml_type type_a, ggml_type type_b) {
        ggml_context * meta = nullptr;
        gguf_init_params gp = { true, &meta };
        gguf_context * g = gguf_init_from_file(path.c_str(), gp);
        if (!g) DIE("cannot read %s", path.c_str());
        const int64_t ka = gguf_find_key(g, "adapter.lora.alpha");
        const float alpha = ka >= 0 ? gguf_get_val_f32(g, ka) : 0.0f;
        auto out_type = [&](const ggml_tensor * t, bool is_a) {
            const ggml_type type = is_a ? type_a : type_b;
            return type == GGML_TYPE_COUNT ? t->type : type;
        };

        // groups by layer, in the order their A rows are laid out
        std::vector<std::vector<std::string>> groups;
        for (int il = 0; il < (int) M.layers.size(); ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            for (auto names : std::vector<std::vector<const char *>>{{"attn_qkv", "attn_gate"}, {"attn_q", "attn_k", "attn_v"}, {"ffn_gate", "ffn_up"}}) {
                std::vector<std::string> grp;
                for (const char * nm : names) {
                    if (ggml_get_tensor(meta, (b + nm + ".weight.lora_a").c_str())) grp.push_back(b + nm + ".weight");
                }
                if (grp.size() > 1) groups.push_back(grp);
            }
        }
        std::unordered_set<std::string> grouped, stacked;
        for (auto & grp : groups) grouped.insert(grp.begin(), grp.end());

        const int n_tensors = (int) gguf_get_n_tensors(g);
        ggml_init_params ip = { ggml_tensor_overhead() * (n_tensors + 2 * groups.size() + 8), nullptr, true };
        ctx = ggml_init(ip);
        for (auto & grp : groups) {
            ggml_tensor * a0 = ggml_get_tensor(meta, (grp[0] + ".lora_a").c_str());
            ggml_tensor * cat = ggml_new_tensor_2d(ctx, out_type(a0, true), a0->ne[0], a0->ne[1] * (int64_t) grp.size());
            a_cat[grp[0]] = cat;
            for (size_t i = 0; i < grp.size(); ++i) {
                ggml_tensor * ai = ggml_get_tensor(meta, (grp[i] + ".lora_a").c_str());
                GGML_ASSERT(ai->type == a0->type && ai->ne[0] == a0->ne[0] && ai->ne[1] == a0->ne[1]);
                ab[grp[i]].a = ggml_view_2d(ctx, cat, ai->ne[0], ai->ne[1], cat->nb[1], i * ai->ne[1] * cat->nb[1]);
            }
            ggml_tensor * b0 = ggml_get_tensor(meta, (grp[0] + ".lora_b").c_str());
            bool same = true;
            for (auto & nm : grp) {
                ggml_tensor * bi = ggml_get_tensor(meta, (nm + ".lora_b").c_str());
                same = same && bi && bi->type == b0->type && bi->ne[0] == b0->ne[0] && bi->ne[1] == b0->ne[1];
            }
            if (same) {
                ggml_tensor * st = ggml_new_tensor_3d(ctx, out_type(b0, false), b0->ne[0], b0->ne[1], (int64_t) grp.size());
                b_stack[grp[0]] = st;
                for (size_t i = 0; i < grp.size(); ++i) {
                    ab[grp[i]].b = ggml_view_2d(ctx, st, b0->ne[0], b0->ne[1], st->nb[1], i * st->nb[2]);
                    stacked.insert(grp[i]);
                }
            }
        }
        for (int i = 0; i < n_tensors; ++i) {
            std::string name = gguf_get_tensor_name(g, i);
            ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
            const bool is_a = name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_a") == 0;
            const std::string base = name.substr(0, name.size() - 7);
            rank = (int) (is_a ? t->ne[1] : t->ne[0]);
            if (is_a ? grouped.count(base) : stacked.count(base)) continue;
            ggml_tensor * d = ggml_new_tensor_2d(ctx, out_type(t, is_a), t->ne[0], t->ne[1]);
            ggml_set_name(d, name.c_str());
            (is_a ? ab[base].a : ab[base].b) = d;
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) DIE("cannot allocate the LoRA");
        const float scale = (alpha > 0 ? alpha / rank : 1.0f) * user_scale;

        // read the data: every tensor is a whole tensor or a view into a group's A
        std::ifstream f(path, std::ios::binary);
        const size_t data_off = gguf_get_data_offset(g);
        std::vector<char> raw, conv;
        std::vector<float> fl;
        for (int i = 0; i < n_tensors; ++i) {
            std::string name = gguf_get_tensor_name(g, i);
            ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
            const std::string base = name.substr(0, name.size() - 7);
            const bool is_a = name.compare(name.size() - 7, 7, ".lora_a") == 0;
            ggml_tensor * d = is_a ? ab[base].a : ab[base].b;
            raw.resize(ggml_nbytes(t));
            f.seekg(data_off + gguf_get_tensor_offset(g, i));
            f.read(raw.data(), raw.size());
            const char * src = raw.data();
            if (d->type != t->type || (!is_a && scale != 1.0f)) {
                const int64_t n = ggml_nelements(t);
                fl.resize(n);
                if (t->type == GGML_TYPE_F32) {
                    memcpy(fl.data(), raw.data(), n * sizeof(float));
                } else {
                    ggml_get_type_traits(t->type)->to_float(raw.data(), fl.data(), n);
                }
                if (!is_a) for (float & v : fl) v *= scale;
                conv.resize(ggml_row_size(d->type, t->ne[0]) * t->ne[1]);
                ggml_quantize_chunk(d->type, fl.data(), conv.data(), 0, t->ne[1], t->ne[0], nullptr);
                src = conv.data();
            }
            const size_t nbytes = ggml_row_size(d->type, t->ne[0]) * t->ne[1];
            if (d->view_src) {
                ggml_backend_tensor_set(d->view_src, src, d->view_offs, nbytes);
            } else {
                ggml_backend_tensor_set(d, src, 0, nbytes);
            }
        }
        for (auto & [name, w] : ab) {
            ggml_tensor * mw = nullptr;
            for (const auto & [mn, mt] : M.tensors_by_name) if (mn == name) { mw = mt; break; }
            if (!mw || !w.a || !w.b || mw->ne[0] != w.a->ne[0] || mw->ne[1] != w.b->ne[1]) DIE("LoRA tensor %s does not match the model", name.c_str());
        }
        fprintf(stderr, "lora: %zu linears, rank %d, scale %.3f (folded into B), A %s, B %s, %zu shared-input groups (%zu stacked B), %.0f MiB\n",
                ab.size(), rank, scale, ggml_type_name(ab.begin()->second.a->type), ggml_type_name(ab.begin()->second.b->type), groups.size(),
                b_stack.size(),
                ggml_backend_buffer_get_size(buf) / 1048576.0);
        gguf_free(g);
        ggml_free(meta);
    }
};

// --temp T: sampled decoding by Gumbel-max. The target emits argmax(l + T g) = argmax(l/T + g), an exact sample
// from softmax(l/T) as long as g (Gumbel per position and token) is independent of the logits at its position;
// here g depends only on (seed, position, token), and the logits at a position only on the noise at earlier ones.
// The draft adds the same T g, so its tree ranks children by softmax((l_d + T g) / --draft-temp): it knows which
// way the noise pushes, and verification stays the greedy walk of T = 0
// (research/2026-11-26-noise-aware-sampled-drafting.md)
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31;
    return x;
}

struct noise_t {
    static constexpr int R = 128;             // positions held at once, a ring by position
    // --top-k / --top-p (candidate mode, top_k > 0): the heads return their top-k logits and the noise is added
    // on the host to the kept ones only (the draft keeps a VRAM table for its MTP guesses alone, which take the noised
    // argmax without a mask); --draft-top-k / --draft-top-p: the draft's own mask
    int top_k = 0, dtop_k = 0;
    float top_p = 1.0f, dtop_p = 1.0f;
    bool cand() const { return T > 0 && top_k > 0; }
    // --draft-blind: the draft ranks by its own softmax(l/T) over its kept set, ignoring the noise (and the MTP
    // guesses take its plain argmax), as a draft for standard speculative sampling would; the target is unchanged
    bool blind = false;
    float T = 0.0f;
    uint64_t seed = 0;
    int V = 0;
    long n_rows = 0, n_ahead = 0;   // columns uploaded, and of those made ahead by the worker
    double t_fill = 0;

    void init(float T_, uint64_t seed_, int V_) { T = T_; seed = seed_; V = V_; }
    // T g for (pos, tok): g = -log(E), E = -log(u), u uniform in (0, 1) from 53 hashed bits; E from 1 - u
    // when u > 1/2, where float u would round the large-g tail
    float at(int64_t pos, int64_t tok) const {
        const uint64_t k = mix64(mix64(seed ^ ((uint64_t) pos * 0x9E3779B97F4A7C15ULL)) ^ (uint64_t) tok) >> 11;
        const double u = ((double) k + 0.5) * 0x1p-53;
        const float E = k < (1ULL << 52) ? -logf((float) u) : -log1pf(-(float) (((double) ((1ULL << 53) - k) - 0.5) * 0x1p-53));
        return -T * logf(E);
    }
};
static noise_t g_noise;

// a row's candidates (logit, token), any order, to its kept set, sorted by logit: the k largest, then the smallest
// prefix of those holding p of softmax(l/T) over them (the HF / vLLM order: temperature, top-k, top-p)
static void keep_set(std::vector<std::pair<float, int32_t>> & c, int k, float p, float T) {
    std::sort(c.begin(), c.end(), std::greater<>());
    if ((int) c.size() > k) c.resize(k);
    if (p >= 1.0f || c.empty()) return;
    double z = 0, cum = 0;
    for (const auto & x : c) z += exp((double) (x.first - c[0].first) / T);
    size_t n = 0;
    for (; n < c.size() && cum < p * z; ++n) cum += exp((double) (c[n].first - c[0].first) / T);
    c.resize(std::max<size_t>(n, 1));
}

// the sample: argmax over the kept set of l + T g at position pos
static int32_t sample_kept(const std::vector<std::pair<float, int32_t>> & c, int64_t pos) {
    int32_t best = c[0].second;
    float bs = -INFINITY;
    for (const auto & [l, t] : c) {
        const float v = l + g_noise.at(pos, t);
        if (v > bs) { bs = v; best = t; }
    }
    return best;
}

// a draft forward's inputs (graph inputs placed on the GPU, noise columns) are copied on the compute stream without
// a synchronize per copy: g_upload_async is set only while forward() prepares its inputs, so the streamer's own
// uploads (another stream) stay synchronous. The host data may be pageable: such a copy returns once it is staged
static ggml_backend_t g_gpu_async   = nullptr;
static bool           g_upload_async = false;
static void set_tensor(ggml_tensor * t, const void * data, size_t off, size_t bytes) {
    if (g_upload_async && g_gpu_async && t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
        ggml_backend_tensor_set_async(g_gpu_async, t, data, off, bytes);
    } else {
        ggml_backend_tensor_set(t, data, off, bytes);
    }
}

// one net's copy of the noise in VRAM, [n, R] f32, row j of a column for token order[j] (the draft's cut head).
// A column is ~100k hashes and logs (~0.5 ms with 8 threads) and is needed the first time a forward reaches its
// position, with the GPU idle; positions grow within a request, so a worker thread makes the next ones while
// the GPU computes and slots() mostly only uploads
struct noise_tab_t {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         tab = nullptr;
    std::vector<int32_t>  order;
    std::vector<int64_t>  dev_pos;
    std::vector<float>    tmp;

    static constexpr int AHEAD = 12;           // positions made ahead of the furthest one used
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    noise_t want;                              // seed and T of the request being served
    int64_t want_lo = 0, want_hi = -1;         // make [want_lo, want_hi]
    struct col_t { uint64_t seed; float T; std::vector<float> v; };
    std::map<int64_t, col_t> ready;

    ~noise_tab_t() {
        if (worker.joinable()) {
            { std::lock_guard<std::mutex> l(mu); stop = true; }
            cv.notify_all();
            worker.join();
        }
    }

    void fill(const noise_t & nz, int64_t p, float * out, int nt) const {
        const int n = (int) tab->ne[0];
        auto run = [&](int k) {
            for (int j = (int) ((int64_t) n * k / nt); j < (int) ((int64_t) n * (k + 1) / nt); ++j) out[j] = nz.at(p, order.empty() ? j : order[j]);
        };
        if (nt == 1) { run(0); return; }
        std::vector<std::thread> th;
        for (int k = 0; k < nt; ++k) th.emplace_back(run, k);
        for (auto & t : th) t.join();
    }

    void work() {
        std::unique_lock<std::mutex> l(mu);
        while (true) {
            cv.wait(l, [&] { return stop || next_missing() >= 0; });
            if (stop) return;
            const int64_t p = next_missing();
            const noise_t nz = want;
            l.unlock();
            std::vector<float> v(tab->ne[0]);
            fill(nz, p, v.data(), 2);
            l.lock();
            if (nz.seed == want.seed && nz.T == want.T) ready[p] = {nz.seed, nz.T, std::move(v)};
        }
    }
    // the lowest wanted position neither made nor on the GPU (call with mu held), or -1
    int64_t next_missing() const {
        for (int64_t p = want_lo; p <= want_hi; ++p) {
            auto it = ready.find(p);
            if (it != ready.end() && it->second.seed == want.seed && it->second.T == want.T) continue;
            if (dev_pos[p % noise_t::R] == p && dev_seed == want.seed && dev_T == want.T) continue;
            return p;
        }
        return -1;
    }
    uint64_t dev_seed = 0;
    float dev_T = 0.0f;
    // every column stale (a request with other noise)
    void clear() {
        std::lock_guard<std::mutex> l(mu);
        dev_pos.assign(dev_pos.size(), -1);
        ready.clear();
    }

    void init(int n, const std::vector<int32_t> & order_, ggml_backend_buffer_type_t buft) {
        order = order_;
        ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        tab = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, noise_t::R);
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) DIE("--temp: cannot allocate the noise table");
        dev_pos.assign(noise_t::R, -1);
        if (!worker.joinable()) worker = std::thread([this] { work(); });
    }
    // each position's column, uploaded if stale; all of them must fit in the ring together. -1 (a level's padding
    // rows) takes the newest position's column, already uploaded; rows more than R - 1 behind the newest are clamped
    // to the window's start: their argmax is not used (a prefill's earlier rows, kept for their hidden states)
    std::vector<int32_t> slots(std::vector<int64_t> pos) {
        int64_t mx = 0;
        for (int64_t p : pos) mx = std::max(mx, p);
        for (int64_t & p : pos) p = p < 0 ? mx : std::max(p, mx - (noise_t::R - 1));   // -1: don't care
        const int n = (int) tab->ne[0];
        std::vector<int32_t> s(pos.size());
        std::unique_lock<std::mutex> l(mu);
        if (dev_seed != g_noise.seed || dev_T != g_noise.T) {   // a new request's noise: every column is stale
            dev_pos.assign(noise_t::R, -1);
            dev_seed = g_noise.seed;
            dev_T = g_noise.T;
        }
        for (size_t i = 0; i < pos.size(); ++i) {
            const int slot = (int) (pos[i] % noise_t::R);
            if (dev_pos[slot] != pos[i]) {
                const double t0 = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                auto it = ready.find(pos[i]);
                if (it != ready.end() && it->second.seed == g_noise.seed && it->second.T == g_noise.T) {
                    set_tensor(tab, it->second.v.data(), (size_t) slot * tab->nb[1], (size_t) n * sizeof(float));
                    ready.erase(it);
                    g_noise.n_ahead++;
                } else {
                    l.unlock();
                    tmp.resize(n);
                    fill(g_noise, pos[i], tmp.data(), 8);
                    l.lock();
                    set_tensor(tab, tmp.data(), (size_t) slot * tab->nb[1], (size_t) n * sizeof(float));
                }
                dev_pos[slot] = pos[i];
                g_noise.n_rows++;
                g_noise.t_fill += std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - t0;
            }
            s[i] = slot;
        }
        for (size_t i = 0; i < pos.size(); ++i) if (dev_pos[s[i]] != pos[i]) DIE("--temp: one forward spans more than %d positions", noise_t::R);
        // what the next forwards will reach; columns for older positions are no longer wanted
        want = g_noise;
        want_lo = mx + 1;
        want_hi = mx + AHEAD;
        for (auto it = ready.begin(); it != ready.end();) {
            it = (it->first < mx - (noise_t::R - 1) || it->second.seed != want.seed || it->second.T != want.T) ? ready.erase(it) : std::next(it);
        }
        l.unlock();
        cv.notify_one();
        return s;
    }
};

// --elastic: weights the streamer split by rows over several cache tails. A placeholder (no data) stands for
// the whole matrix in `staged`; its product is the parts' products stacked
static std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> g_split;

static ggml_tensor * mul_w(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x) {
    auto it = g_split.find(w);
    if (it == g_split.end()) return ggml_mul_mat(ctx, w, x);
    ggml_tensor * y = nullptr;
    for (ggml_tensor * part : it->second) {
        ggml_tensor * yp = ggml_mul_mat(ctx, part, x);
        y = y ? ggml_concat(ctx, y, yp, 0) : yp;
    }
    return y;
}

struct net_t {
    llama_model *        lm   = nullptr;
    lora_t *             lora = nullptr;
    hparams_t            hp;
    ggml_backend_sched_t sched = nullptr;
    const void * sched_graph = nullptr;   // the cached forward graph the scheduler holds allocated (graph_cache_t)

    const llama_model & m() const { return *lm; }

    // --residual: this net's streamed matrices hold W - W_base (llama-residual), so each product
    // adds the base net's own (the draft's weights, already in VRAM)
    const net_t * base = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> base_w;
    // --residual-shared: target matrices that are the draft's own (no residual): their product is the base's
    // alone, and the streamer never copies them
    std::unordered_set<const ggml_tensor *> shared_w;

    noise_tab_t * noise = nullptr;           // --temp

    // the token embeddings as a CUDA tensor over the same pinned host memory (zero-copy): the few rows a forward
    // looks up are read over PCIe by the GPU, so the forward is one CUDA graph instead of a CPU lookup before it and
    // one before each MTP step, each a GPU -> host -> GPU round trip of ~150 us
    ggml_tensor * tok_embd_dev = nullptr;
    ggml_tensor * embd() const { return tok_embd_dev ? tok_embd_dev : lm->tok_embd; }

    ggml_tensor * delta(ggml_context * ctx, ggml_tensor * y, const lora_t::ab_t & w, ggml_tensor * ax) const {
        return ggml_add(ctx, y, ggml_mul_mat(ctx, w.b, ax));
    }

    // w x (+ the LoRA delta of w); `wc` is the tensor actually multiplied, w or its staged copy.
    // use_lora false: the bare product, which is what a --residual target adds (the LoRA is the draft's alone)
    ggml_tensor * mm(ggml_context * ctx, ggml_tensor * w, ggml_tensor * wc, ggml_tensor * x, bool use_lora = true) const {
        if (base && shared_w.count(w)) {
            ggml_tensor * bw = base_w.at(w);
            return base->mm(ctx, bw, bw, x, false);
        }
        ggml_tensor * y = mul_w(ctx, wc, x);
        if (base) {
            auto bt = base_w.find(w);
            if (bt != base_w.end()) y = ggml_add(ctx, y, base->mm(ctx, bt->second, bt->second, x, false));
        }
        if (lora && use_lora) {
            auto it = lora->ab.find(w->name);
            if (it != lora->ab.end()) y = delta(ctx, y, it->second, ggml_mul_mat(ctx, it->second.a, x));
        }
        return y;
    }

    // --draft-vocab: the lm_head cut to a subset of its rows (frequency-ranked tokens) and each row's
    // token id. The draft can then only propose those tokens, but its every level forward reads a
    // fraction of the head; the target's --residual-head still adds the full draft head.
    ggml_tensor * head = nullptr, * head_ids = nullptr;
    ggml_context * head_ctx = nullptr;
    ggml_backend_buffer_t head_buf = nullptr;

    std::vector<int32_t> head_tok;   // host copy of head_ids

    ggml_tensor * out() const { return head ? head : m().output; }

    // head row indices (a 1-d I32 tensor) to token ids
    ggml_tensor * tok_of(ggml_context * c, ggml_tensor * idx) const {
        if (!head) return idx;
        return ggml_reshape_1d(c, ggml_get_rows(c, head_ids, idx), ggml_nelements(idx));
    }

    void cut_head(const std::vector<int32_t> & ids, ggml_backend_buffer_type_t buft) {
        const ggml_tensor * W = m().output;
        if (!W->buffer || ggml_backend_buffer_is_host(W->buffer)) DIE("--draft-vocab needs the draft's lm_head in VRAM");
        const size_t rb = W->nb[1];
        std::vector<uint8_t> rows(ids.size() * rb);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= W->ne[1]) DIE("--draft-vocab: token %d outside the lm_head", ids[i]);
            ggml_backend_tensor_get(W, rows.data() + i * rb, (size_t) ids[i] * rb, rb);
        }
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        head_ctx = ggml_init(ip);
        head     = ggml_new_tensor_2d(head_ctx, W->type, W->ne[0], (int64_t) ids.size());
        head_ids = ggml_new_tensor_2d(head_ctx, GGML_TYPE_I32, 1, (int64_t) ids.size());
        head_buf = ggml_backend_alloc_ctx_tensors_from_buft(head_ctx, buft);
        ggml_backend_tensor_set(head, rows.data(), 0, rows.size());
        ggml_backend_tensor_set(head_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
        head_tok = ids;
    }

    // --draft-vocab under --residual-head: the head's rows reordered in place, the cut's tokens first (in ids order)
    // and then the others by id, so the cut head is a view of its first rows rather than a copy (the copy's VRAM,
    // ~280 MiB at 96k rows, goes to target layers). The target's residual head must get the same order, and its rows
    // be read back through the permutation returned (row -> token)
    std::vector<int32_t> view_head(const std::vector<int32_t> & ids, ggml_backend_buffer_type_t buft) {
        ggml_tensor * W = m().output;
        if (!W->buffer || ggml_backend_buffer_is_host(W->buffer)) DIE("--draft-vocab needs the draft's lm_head in VRAM");
        const int64_t V = W->ne[1];
        const size_t rb = W->nb[1];
        std::vector<int32_t> perm = ids;
        std::vector<bool> in(V, false);
        for (int32_t t : ids) {
            if (t < 0 || t >= V) DIE("--draft-vocab: token %d outside the lm_head", t);
            in[t] = true;
        }
        for (int32_t t = 0; t < V; ++t) if (!in[t]) perm.push_back(t);
        std::vector<uint8_t> old(ggml_nbytes(W)), rows(ggml_nbytes(W));
        ggml_backend_tensor_get(W, old.data(), 0, old.size());
        for (int64_t i = 0; i < V; ++i) memcpy(rows.data() + i * rb, old.data() + (size_t) perm[i] * rb, rb);
        ggml_backend_tensor_set(W, rows.data(), 0, rows.size());
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        head_ctx = ggml_init(ip);
        head     = ggml_new_tensor_2d(head_ctx, W->type, W->ne[0], (int64_t) ids.size());
        head_ids = ggml_new_tensor_2d(head_ctx, GGML_TYPE_I32, 1, (int64_t) ids.size());
        if (ggml_backend_tensor_alloc(W->buffer, head, W->data) != GGML_STATUS_SUCCESS) DIE("--draft-vocab: head view failed");
        head_buf = ggml_backend_alloc_ctx_tensors_from_buft(head_ctx, buft);   // head_ids only: head is already placed
        ggml_backend_tensor_set(head_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
        head_tok = ids;
        return perm;
    }

    // Linears of one input whose weights lie back to back in one buffer (same type and row size)
    // run as one product over a tensor spanning them: one kernel and one quantization of the input
    // instead of one per linear. Keyed by the first weight; staged copies never qualify.
    std::unordered_map<const ggml_tensor *, ggml_tensor *> fused;
    ggml_context * fused_ctx = nullptr;

    void init_fused() {
        std::vector<std::vector<ggml_tensor *>> runs;
        for (const llama_layer & L : m().layers) {
            for (auto run : std::vector<std::vector<ggml_tensor *>>{{L.wqkv, L.wqkv_gate}, {L.ssm_beta, L.ssm_alpha},
                                                                    {L.wq, L.wk, L.wv}, {L.ffn_gate, L.ffn_up}}) {
                bool ok = run[0] && run[0]->buffer && ggml_n_dims(run[0]) == 2;
                for (size_t i = 0; ok && i < run.size(); ++i) {
                    ggml_tensor * w = run[i];
                    ok = w && w->buffer == run[0]->buffer && w->type == run[0]->type && w->ne[0] == run[0]->ne[0] &&
                         ggml_n_dims(w) == 2 && ggml_is_contiguous(w) &&
                         (i == 0 || (const char *) w->data == (const char *) run[i - 1]->data + ggml_nbytes(run[i - 1]));
                }
                if (ok) runs.push_back(run);
            }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * (runs.size() + 1), nullptr, true };
        fused_ctx = ggml_init(ip);
        for (auto & run : runs) {
            int64_t rows = 0;
            for (ggml_tensor * w : run) rows += w->ne[1];
            ggml_tensor * t = ggml_new_tensor_2d(fused_ctx, run[0]->type, run[0]->ne[0], rows);
            t->data   = run[0]->data;
            t->buffer = run[0]->buffer;
            ggml_format_name(t, "%s+%zu", run[0]->name, run.size() - 1);
            fused[run[0]] = t;
        }
    }

    // several linears of the same input; a LoRA group shares one A product (and one B product when
    // its B matrices are stacked). Outputs may be strided views.
    std::vector<ggml_tensor *> mm_shared(ggml_context * ctx, const std::vector<ggml_tensor *> & ws,
                                         const std::vector<ggml_tensor *> & wcs, ggml_tensor * x, bool use_lora = true) const {
        const int64_t n = x->ne[1];
        if (base) {
            bool any = false;
            for (ggml_tensor * w : ws) any = any || shared_w.count(w);
            if (any) {   // the target has no LoRA, so each product alone loses nothing
                std::vector<ggml_tensor *> ys;
                for (size_t i = 0; i < ws.size(); ++i) ys.push_back(mm(ctx, ws[i], wcs[i], x, false));
                return ys;
            }
        }
        ggml_tensor * F = nullptr;                                            // [sum of rows, n]
        auto fit = fused.find(ws[0]);
        if (fit != fused.end() && wcs == ws) F = ggml_mul_mat(ctx, fit->second, x);
        std::vector<ggml_tensor *> ys;
        int64_t off = 0;
        for (size_t i = 0; i < ws.size(); ++i) {
            ys.push_back(F ? ggml_view_2d(ctx, F, ws[i]->ne[1], n, F->nb[1], off * sizeof(float)) : mul_w(ctx, wcs[i], x));
            off += ws[i]->ne[1];
        }
        if (base && base_w.count(ws[0])) {
            std::vector<ggml_tensor *> bws;
            for (ggml_tensor * w : ws) bws.push_back(base_w.at(w));
            std::vector<ggml_tensor *> bys = base->mm_shared(ctx, bws, bws, x, false);
            for (size_t i = 0; i < ws.size(); ++i) ys[i] = ggml_add(ctx, ys[i], bys[i]);
        }
        if (!lora || !use_lora) return ys;

        auto it = lora->a_cat.find(ws[0]->name);
        if (it == lora->a_cat.end()) {
            for (size_t i = 0; i < ws.size(); ++i) {
                auto jt = lora->ab.find(ws[i]->name);
                if (jt != lora->ab.end()) ys[i] = delta(ctx, ys[i], jt->second, ggml_mul_mat(ctx, jt->second.a, x));
            }
            return ys;
        }
        const int64_t r = lora->rank, m = (int64_t) ws.size();
        ggml_tensor * ax = ggml_mul_mat(ctx, it->second, x);                 // [r * m, n]
        auto st = lora->b_stack.find(ws[0]->name);
        if (st != lora->b_stack.end()) {
            const int64_t out = ws[0]->ne[1];
            ggml_tensor * D = ggml_mul_mat(ctx, st->second, ggml_view_3d(ctx, ax, r, n, m, ax->nb[1], r * sizeof(float), 0));
            if (F) {
                // one add over all members: the fused output seen as [out, n, m]
                ggml_tensor * G = ggml_add(ctx, ggml_view_3d(ctx, F, out, n, m, F->nb[1], out * sizeof(float), 0), D);
                for (int64_t i = 0; i < m; ++i) ys[i] = ggml_view_2d(ctx, G, out, n, G->nb[1], i * G->nb[2]);
            } else {
                for (int64_t i = 0; i < m; ++i) ys[i] = ggml_add(ctx, ys[i], ggml_view_2d(ctx, D, out, n, D->nb[1], i * D->nb[2]));
            }
            return ys;
        }
        for (int64_t i = 0; i < m; ++i) {
            const lora_t::ab_t & w = lora->ab.at(ws[i]->name);
            ggml_tensor * axi = ggml_view_2d(ctx, ax, r, n, ax->nb[1], i * r * ggml_element_size(ax));
            ys[i] = delta(ctx, ys[i], w, axi);
        }
        return ys;
    }
};

static hparams_t read_hparams(const llama_model & m) {
    const auto & h = m.hparams;
    hparams_t hp;
    hp.n_embd     = h.n_embd;
    hp.n_layer    = h.n_layer();
    hp.n_head     = h.n_head(0);
    hp.n_head_kv  = 0;
    hp.head_dim   = h.n_embd_head_k();
    hp.n_rot      = h.n_rot();
    hp.n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(&m));
    for (int i = 0; i < 4; ++i) hp.sections[i] = h.rope_sections[i];
    hp.rope_type  = llama_model_rope_type(&m);
    hp.n_ctx_orig = h.n_ctx_orig_yarn;
    hp.freq_base  = h.rope_freq_base_train;
    hp.freq_scale = h.rope_freq_scale_train;
    hp.eps        = h.f_norm_rms_eps;
    hp.d_conv     = h.ssm_d_conv;
    hp.d_inner    = h.ssm_d_inner;
    hp.S          = h.ssm_d_state;
    hp.H_k        = h.ssm_n_group;
    hp.H_v        = h.ssm_dt_rank;
    hp.conv_ch    = hp.d_inner + 2 * hp.H_k * hp.S;
    hp.recr.resize(hp.n_layer);
    for (int il = 0; il < hp.n_layer; ++il) {
        hp.recr[il] = h.is_recr(il);
        if (!hp.recr[il]) hp.n_head_kv = h.n_head_kv(il);
    }
    if (hp.d_conv != 4)             DIE("conv kernel %d unsupported", hp.d_conv);
    if (hp.d_inner != hp.S * hp.H_v) DIE("unexpected GDN shapes");
    return hp;
}

static bool same_arch(const hparams_t & a, const hparams_t & b) {
    return a.n_embd == b.n_embd && a.n_layer == b.n_layer && a.n_head == b.n_head && a.n_head_kv == b.n_head_kv &&
           a.head_dim == b.head_dim && a.conv_ch == b.conv_ch && a.H_v == b.H_v && a.recr == b.recr;
}

// big matrices of the decoder layers; the rest (norms, conv, gates' biases) stays on the GPU
static const char * STREAMED_MATS =
    "(attn_qkv|attn_gate|ssm_out|ssm_alpha|ssm_beta|attn_q|attn_k|attn_v|attn_output|ffn_up|ffn_down|ffn_gate)\\.weight";

// `n` of `L` decoder layers spread evenly, so that the copy stream keeps a streamed layer queued
// while each resident one computes (the forward is transfer-bound)
static std::vector<int> spread(int n, int L) {
    std::vector<int> out;
    for (int k = 0; k < n; ++k) out.push_back((int) ((2LL * k + 1) * L / (2LL * n)));
    return out;
}

// `n` of the layers whose sizes are `sz` spread over the model, or with n < 0 as many as fit in
// `budget` bytes
static std::vector<int> resident_layers(const std::vector<size_t> & sz, int n, size_t budget) {
    const int L = (int) sz.size();
    if (n > L) DIE("--resident %d: the model has %d decoder layers", n, L);
    if (n >= 0) return spread(n, L);
    std::vector<int> best;
    for (int k = 1; k <= L; ++k) {
        std::vector<int> s = spread(k, L);
        size_t total = 0;
        for (int il : s) total += sz[il];
        if (total > budget) break;
        best = s;
    }
    return best;
}

// stream: the decoder matrices and, unless `head_resident`, the lm_head go to pinned host
// memory (the streamer copies the layers it keeps resident into VRAM itself)
static llama_model * load_model(const std::string & path, bool stream, bool head_host, bool head_resident = false,
                                bool load_mtp = false) {
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) DIE("no GPU device");
    static std::vector<std::string> patterns;  // overrides keep pointers to these
    patterns.reserve(16);
    std::vector<llama_model_tensor_buft_override> ov;
    if (stream) {
        std::string p = std::string("blk\\.[0-9]+\\.") + STREAMED_MATS;
        if (!head_resident) p += "|^output\\.weight$";  // anchored: regex_search would also match attn_output
        patterns.push_back(p);
        ov.push_back({patterns.back().c_str(), ggml_backend_dev_host_buffer_type(gpu)});
    } else if (head_host) {
        patterns.push_back("^output\\.weight$");
        ov.push_back({patterns.back().c_str(), ggml_backend_dev_host_buffer_type(gpu)});
    }
    ov.push_back({nullptr, nullptr});

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers          = 999;
    mp.load_mode             = LLAMA_LOAD_MODE_NONE;  // pinned host buffers, not the file mapping
    mp.lazy_mode             = LLAMA_LAZY_MODE_OFF;
    mp.tensor_buft_overrides = ov.data();
    mp.load_mtp              = load_mtp;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) DIE("failed to load %s", path.c_str());
    return m;
}

// x times an orthonormal Hadamard matrix h, blockwise along x's first dimension (memory_t::rot_k / rot_v);
// h == nullptr: x unchanged
static ggml_tensor * hadamard(ggml_context * c, ggml_tensor * h, ggml_tensor * x) {
    if (!h) return x;
    ggml_tensor * xc = ggml_is_contiguous(x) ? x : ggml_cont(c, x);
    ggml_tensor * y = ggml_mul_mat(c, h, ggml_reshape_2d(c, xc, h->ne[0], ggml_nelements(x) / h->ne[0]));
    return ggml_reshape(c, y, xc);
}

// ---------------------------------------------------------------------------------------------
// memory shared by both models

struct memory_t {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    int n_ctx = 0, n_pool = 0;
    std::vector<ggml_tensor *> k, v;          // attention: [head_dim*n_head_kv, n_ctx], type_k / type_v
    ggml_type type_k = GGML_TYPE_F16, type_v = GGML_TYPE_F16;
    size_t bytes_kv = 0, bytes_pool = 0;      // for the startup report
    // Hadamard rotations of a quantized KV cache, as stock llama.cpp's llama_kv_cache does (#21038):
    // K (and Q) per head, so q.k is unchanged and outlier channels spread before quantization; V in
    // 64-wide blocks, rotated back after attention (H is orthonormal and symmetric: H H = I).
    // nullptr: not rotated (f16/bf16/f32, or LLAMA_ATTN_ROT_DISABLE=1)
    ggml_tensor * rot_k = nullptr, * rot_v = nullptr;
    std::vector<ggml_tensor *> conv, ssm;     // committed: [conv_ch, 3], [S, S, H_v, 1]
    std::vector<ggml_tensor *> pconv, pssm;   // draft pool: [conv_ch, 3*n_pool], [S*S*H_v, n_pool]

    void init(const hparams_t & hp, int n_ctx_, int n_pool_, ggml_type pool_type, ggml_type type_k_, ggml_type type_v_,
              ggml_backend_buffer_type_t buft) {
        n_ctx  = GGML_PAD(n_ctx_, 256);
        n_pool = n_pool_;
        type_k = type_k_;
        type_v = type_v_;
        // the conv pool is 2% of the pool's bytes and goes through get_rows/set_rows: keep it 16-bit
        const ggml_type conv_pool_type = ggml_is_quantized(pool_type) ? GGML_TYPE_BF16 : pool_type;
        ggml_init_params ip = { ggml_tensor_overhead() * (8 * hp.n_layer + 2), nullptr, true };
        ctx = ggml_init(ip);
        k.assign(hp.n_layer, nullptr); v = k; conv = k; ssm = k; pconv = k; pssm = k;
        const int kv_dim = hp.head_dim * hp.n_head_kv;
        const char * rot_off = getenv("LLAMA_ATTN_ROT_DISABLE");
        const bool rot = !(rot_off && atoi(rot_off)) && hp.head_dim % 64 == 0;
        int n_rot_k = 64;
        while (hp.head_dim % (2 * n_rot_k) == 0) n_rot_k *= 2;
        if (rot && ggml_is_quantized(type_k)) rot_k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_rot_k, n_rot_k);
        if (rot && ggml_is_quantized(type_v)) rot_v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        for (int il = 0; il < hp.n_layer; ++il) {
            if (hp.recr[il]) {
                conv[il]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.conv_ch, hp.d_conv - 1);
                ssm[il]   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hp.S, hp.S, hp.H_v, 1);
                // pool rows are gathered to f32 before use, so they can be stored narrower
                pconv[il] = ggml_new_tensor_2d(ctx, conv_pool_type, hp.conv_ch, (hp.d_conv - 1) * n_pool);
                pssm[il]  = ggml_new_tensor_2d(ctx, pool_type, hp.S * hp.S * hp.H_v, n_pool);
                bytes_pool += ggml_nbytes(pconv[il]) + ggml_nbytes(pssm[il]);
            } else {
                k[il] = ggml_new_tensor_2d(ctx, type_k, kv_dim, n_ctx);
                v[il] = ggml_new_tensor_2d(ctx, type_v, kv_dim, n_ctx);
                bytes_kv += ggml_nbytes(k[il]) + ggml_nbytes(v[il]);
            }
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) DIE("failed to allocate the cache");
        ggml_backend_buffer_clear(buf, 0);
        for (ggml_tensor * h : {rot_k, rot_v}) {
            if (!h) continue;
            // Sylvester construction, scaled to be orthonormal
            const int n = (int) h->ne[0];
            std::vector<float> m((size_t) n * n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) m[(size_t) i * n + j] = (__builtin_popcount(i & j) & 1 ? -1.0f : 1.0f) / sqrtf((float) n);
            ggml_backend_tensor_set(h, m.data(), 0, m.size() * sizeof(float));
        }
    }

    // --mtp: K/V of the draft's MTP block, layer index n_layer, n_mtp cells. Cell q < the committed
    // length C holds the pair (h_{q-1}, t_q) at position q; the draft row at KV cell k puts its
    // pair with its j-th most likely child at cell C + K (k - C + 1) + j (drafter_t::mtp_cell)
    ggml_context *        mtp_ctx = nullptr;
    ggml_backend_buffer_t mtp_buf = nullptr;
    int n_mtp = 0;
    void init_mtp(const hparams_t & hp, ggml_backend_buffer_type_t buft, int n_cells) {
        n_mtp = GGML_PAD(n_cells, 256);
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
        mtp_ctx = ggml_init(ip);
        const int kv_dim = hp.head_dim * hp.n_head_kv;
        k.push_back(ggml_new_tensor_2d(mtp_ctx, type_k, kv_dim, n_mtp));
        v.push_back(ggml_new_tensor_2d(mtp_ctx, type_v, kv_dim, n_mtp));
        mtp_buf = ggml_backend_alloc_ctx_tensors_from_buft(mtp_ctx, buft);
        if (!mtp_buf) DIE("failed to allocate the MTP cache");
        ggml_backend_buffer_clear(mtp_buf, 0);
    }

    void clear_committed() const {
        // zero the committed recurrent state (a new sequence); the KV is masked by position
        std::vector<uint8_t> zeros;
        for (size_t il = 0; il < conv.size(); ++il) {
            for (ggml_tensor * t : {conv[il], ssm[il]}) {
                if (!t) continue;
                zeros.assign(ggml_nbytes(t), 0);
                ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------
// one forward

struct batch_t {
    std::vector<int32_t> tok, pos;            // n tokens and their positions
    int kv_start = 0;                         // their K/V go to cells kv_start..kv_start+n-1
    int n_kv     = 0;                         // attention reads cells [0, n_kv)
    int prefix   = 0;                         // cells [0, prefix) are visible to every token
    std::vector<std::vector<int>> visible;    // per token, further visible cells (ancestors, self)
    std::vector<int32_t> src_slots;           // pool slots whose conv rows are gathered (a draft level,
                                              // whose tree[0]/tree[3] are pool slots), or (empty) the
                                              // committed state
    std::vector<int32_t> tree;                // 4 per token, see ggml_gated_delta_net_tree
    int n_stack = 0;
    int n_dummy = 0;                          // the last n_dummy rows are a level's padding (outputs unused)
    std::vector<int32_t> conv_idx;            // 4 per token: rows of [3 conv rows per source | token inputs]
    std::vector<int32_t> out_conv_idx;        // 3 per output state, same rows
    bool to_pool = false;                     // output states go to pool slots (else: committed, one)
    std::vector<int64_t> out_slots;           // pool slot per output state
    std::vector<int32_t> rows;                // tokens whose next-token distribution is needed
    int topk = 0;                             // 0: argmax per row; >0: top-k log-probs per row
    // --mtp (needs topk > 0): per row and each of its mtp_k most likely next tokens, the MTP block on
    // (the row's hidden state, that token) at the row's position + 1, K/V into MTP cell mtp_cell
    // (row-major, mtp_k per row); it sees MTP cells [0, mtp_prefix) and mtp_visible
    int mtp_k = 1;
    std::vector<int32_t> mtp_cell;
    std::vector<std::vector<int>> mtp_visible;
    int mtp_prefix = 0;
    // --mtp-len 2 (mtp_k 1): the MTP block again on its own output and guess, at the row's position
    // + 2, K/V into mtp_cell2, seeing mtp_visible2; it guesses the token after the guess
    std::vector<int32_t> mtp_cell2;
    std::vector<std::vector<int>> mtp_visible2;
};

// --draft-temp: the draft's probabilities estimate what the model would sample, but a greedy target
// takes the argmax, so a token at p = 0.6 is accepted far more often than 60% of the time. Tree
// scores use p^(1/T), renormalized over the top-k and the remaining mass taken as one outcome
// --draft-skip: decoder layers the draft's forward passes through. Their weights stay loaded, since the
// residual target still adds them, so this saves draft compute only
static const void * g_skip_net = nullptr;
static std::vector<char> g_draft_skip;
static float g_draft_temp = 1.0f;
static float g_draft_temp_tie = -1.0f;   // --draft-temp-tie: temperature when the top two tie (<0: same as --draft-temp)
static FILE * g_spec = nullptr;   // --spec-dump: per step, the reached pair and the candidates for it
static FILE * g_dist = nullptr;   // --dist-dump: keeps each row's unsharpened top-k
// SPX_RELAX_DUMP=FILE: every verified tree with each node's kept set (raw logit, token, its noise) for offline
// study of lossy acceptance rules (research/scripts/relax_sim.py, relax_mc.py)
static FILE * g_relax = nullptr;
struct kept_t { float l; int32_t t; float g; };
// the target's kept sets are recorded per verified row: SPX_RELAX_DUMP, --relax-gain / --relax-const, --q-dump
static bool g_kept_on = false;
static FILE * g_dist_h = nullptr; // --dist-dump: <path>.h.bin, per record the draft's then the target's normed hidden state (f32)
static void sharpen_top_lp(std::vector<float> & lp, int topk, float T) {
    for (size_t r = 0; r + topk <= lp.size(); r += topk) {
        float * l = lp.data() + r;
        float a = 1.0f / T;
        if (g_draft_temp_tie >= 0) {
            // interpolates by q2/q1, so a near-tie keeps more of its runner-up's probability
            float l1 = -INFINITY, l2 = -INFINITY;
            for (int j = 0; j < topk; ++j) {
                if (l[j] > l1) { l2 = l1; l1 = l[j]; }
                else if (l[j] > l2) l2 = l[j];
            }
            const float m = std::isfinite(l2) ? exp(l2 - l1) : 0.0f;
            a = 1.0f / (T + (g_draft_temp_tie - T) * m);
        }
        double sum = 0, z = 0;
        for (int j = 0; j < topk; ++j) {
            if (!std::isfinite(l[j])) continue;
            sum += exp((double) l[j]);
            z += exp((double) a * l[j]);
        }
        z += pow(std::max(0.0, 1.0 - sum), (double) a);
        const float lz = (float) log(z);
        for (int j = 0; j < topk; ++j) if (std::isfinite(l[j])) l[j] = a * l[j] - lz;
    }
}

struct result_t {
    std::vector<int32_t> argmax;              // per row
    std::vector<int32_t> top_ids;             // topk per row
    std::vector<float>   top_lp;
    std::vector<float>   raw_lp;              // --dist-dump: top_lp before --draft-temp
    std::vector<float>   h;                   // --dist-dump: per row, the normed hidden state the head reads
    std::vector<int32_t> mtp_tok;             // --mtp: per row and j, the token the MTP block was given
    std::vector<int32_t> mtp_guess;           // and its argmax: the guess for that token's successor
    std::vector<int32_t> mtp_guess2;          // --mtp-len 2: per row, the guess for the guess's successor
    std::vector<std::vector<kept_t>> dkept;   // SPX_RELAX_DUMP: per row, the draft's kept set (raw logit, token, noise)
};

struct inputs_t {
    ggml_tensor *pos = nullptr, *kv_idx = nullptr, *mask = nullptr, *tree = nullptr, *conv_idx = nullptr,
                *out_conv_idx = nullptr, *slots = nullptr, *slots_conv = nullptr, *src_conv = nullptr, *rows = nullptr;
};

struct shape_t {
    int n, n_kv, n_out, n_src, n_stack, nr;
    bool to_pool;
};

// attention width for a batch that needs cells [0, need): rounded up to KV_BUCKET cells, so the
// graph's shapes (and the draft's CUDA graphs, a re-warm of ~2000 single launches each) change once
// per KV_BUCKET tokens of context, while a long cache is not read (and, quantized, converted to f16
// by flash attention) past what the batch can see
static constexpr int KV_BUCKET = 2048;
static int kv_width(int need, int n_cells) { return std::min(n_cells, GGML_PAD(std::max(need, 1), KV_BUCKET)); }

static shape_t shape_of(const batch_t & b, const memory_t & mem) {
    shape_t sh;
    sh.n       = (int) b.tok.size();
    sh.n_kv    = kv_width(std::max(b.n_kv, b.kv_start + sh.n), mem.n_ctx);
    sh.n_out   = (int) b.out_conv_idx.size() / 3;
    sh.n_src   = (int) b.src_slots.size();
    sh.n_stack = b.n_stack;
    sh.nr      = (int) b.rows.size();
    sh.to_pool = b.to_pool;
    GGML_ASSERT(b.kv_start + sh.n <= mem.n_ctx && b.n_kv <= mem.n_ctx);
    GGML_ASSERT((int) b.tree.size() == 4 * sh.n && (int) b.conv_idx.size() == 4 * sh.n);
    GGML_ASSERT(b.to_pool ? (int) b.out_slots.size() == sh.n_out : sh.n_out <= 1);
    return sh;
}

// host-side values of the inputs
struct host_inputs_t {
    std::vector<int32_t> pos, tree, conv_idx, out_conv_idx, rows, src_conv;
    std::vector<int64_t> kv_idx, slots, slots_conv;
    std::vector<ggml_fp16_t> mask;   // [n, n_kv]
};

static host_inputs_t host_inputs(const batch_t & b, const shape_t & sh) {
    const int n = sh.n;
    host_inputs_t h;
    h.pos.assign(4 * n, 0);   // text tokens: [p, p, p, 0] per section
    for (int i = 0; i < n; ++i) h.pos[i] = h.pos[n + i] = h.pos[2 * n + i] = b.pos[i];
    h.kv_idx.resize(n);
    for (int i = 0; i < n; ++i) h.kv_idx[i] = b.kv_start + i;
    h.mask.assign((size_t) sh.n_kv * n, ggml_fp32_to_fp16(-INFINITY));
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int i = 0; i < n; ++i) {
        ggml_fp16_t * row = h.mask.data() + (size_t) i * sh.n_kv;
        std::fill(row, row + b.prefix, zero);
        for (int j : b.visible[i]) row[j] = zero;
    }
    h.tree = b.tree;
    h.conv_idx = b.conv_idx;
    h.rows = b.rows;
    h.out_conv_idx = b.out_conv_idx;
    for (int s : b.src_slots) for (int j = 0; j < 3; ++j) h.src_conv.push_back(3 * s + j);
    h.slots = b.out_slots;
    for (int64_t s : b.out_slots) for (int j = 0; j < 3; ++j) h.slots_conv.push_back(3 * s + j);
    return h;
}

static void upload(ggml_tensor * t, const void * data, size_t bytes) {
    if (t && bytes) set_tensor(t, data, 0, bytes);
}

template <typename T> static void upload(ggml_tensor * t, const std::vector<T> & v) {
    upload(t, v.data(), v.size() * sizeof(T));
}

static void upload_all(const inputs_t & in, const host_inputs_t & h) {
    upload(in.pos, h.pos);
    upload(in.kv_idx, h.kv_idx);
    upload(in.mask, h.mask);
    upload(in.tree, h.tree);
    upload(in.conv_idx, h.conv_idx);
    upload(in.rows, h.rows);
    upload(in.src_conv, h.src_conv);
    upload(in.out_conv_idx, h.out_conv_idx);
    upload(in.slots, h.slots);
    upload(in.slots_conv, h.slots_conv);
}

static ggml_tensor * rms(ggml_context * c, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w);
}

static ggml_tensor * l2(ggml_context * c, ggml_tensor * x, float eps) {
    const float n = x->ne[0];
    return ggml_scale(c, ggml_rms_norm(c, x, eps / n), 1.0f / sqrtf(n));
}

using staged_t = std::unordered_map<const ggml_tensor *, ggml_tensor *>;

// one decoder layer; `staged` maps streamed weights to their copies in VRAM
// SPX_DUMMY_STATE=1: padding rows read and write the scratch pool slots' GatedDeltaNet states, as before
static const bool g_dummy_state = getenv("SPX_DUMMY_STATE") != nullptr;
// level forwards' padding rows, summed (for the mean per forward)
static long g_n_dummy = 0, g_n_level = 0;

// fused tree conv (ggml_ssm_conv_tree) in level forwards; SPX_NO_CONV_TREE=1 builds the unfused ops
static const bool g_conv_tree = getenv("SPX_NO_CONV_TREE") == nullptr;

static ggml_tensor * build_layer(ggml_context * c, ggml_cgraph * gf, const net_t & net, const memory_t & mem, int il,
                                 ggml_tensor * x, const inputs_t & in, const shape_t & sh, const staged_t * staged) {
    const hparams_t & hp = net.hp;
    const llama_layer & L = net.m().layers[il];
    const int n = sh.n;
    const int S = hp.S, H_k = hp.H_k, H_v = hp.H_v, hd = hp.head_dim;
    const size_t f4 = sizeof(float);
    const int kv_dim = hd * hp.n_head_kv;
    auto stg = [&](ggml_tensor * w) {
        if (staged) {
            auto it = staged->find(w);
            if (it != staged->end()) return it->second;
        }
        return w;
    };
    auto mm = [&](ggml_tensor * w, ggml_tensor * a) { return net.mm(c, w, stg(w), a); };
    auto mm2 = [&](std::vector<ggml_tensor *> ws, ggml_tensor * a) {
        std::vector<ggml_tensor *> wcs;
        for (ggml_tensor * w : ws) wcs.push_back(stg(w));
        return net.mm_shared(c, ws, wcs, a);
    };

    ggml_tensor * res = x;
    ggml_tensor * cur = rms(c, x, L.attn_norm, hp.eps);

    if (hp.recr[il]) {
        auto qz = mm2({L.wqkv, L.wqkv_gate}, cur);
        ggml_tensor * qkv  = qz[0];                                            // [conv_ch, n]
        ggml_tensor * z    = qz[1];                                            // [d_inner, n]
        auto ba = mm2({L.ssm_beta, L.ssm_alpha}, cur);
        ggml_tensor * beta = ggml_sigmoid(c, ba[0]);                           // [H_v, n]
        ggml_tensor * a    = ggml_softplus(c, ggml_add(c, ba[1], L.ssm_dt));
        ggml_tensor * g    = ggml_mul(c, a, L.ssm_a);
        beta = ggml_reshape_4d(c, beta, 1, H_v, n, 1);
        g    = ggml_reshape_4d(c, g,    1, H_v, n, 1);

        // causal conv over each token's three predecessors along its path: gather the
        // windows from [source conv rows | token inputs], then a length-4 ssm_conv per token
        ggml_tensor * conv;
        if (sh.n_src > 0 && sh.n_out > 0 && sh.to_pool && g_conv_tree) {
            // the same in one kernel (a level forward: sources and outputs in the pool)
            conv = ggml_ssm_conv_tree(c, mem.pconv[il], ggml_reshape_2d(c, L.ssm_conv1d, 4, hp.conv_ch), qkv,
                                      in.src_conv, in.conv_idx, in.out_conv_idx, in.slots_conv);
        } else {
        ggml_tensor * src = sh.n_src > 0 ? ggml_get_rows(c, mem.pconv[il], in.src_conv) : mem.conv[il];
        ggml_tensor * X   = ggml_concat(c, src, qkv, 1);                       // [conv_ch, R + n]
        ggml_tensor * win = ggml_get_rows(c, X, in.conv_idx);                  // [conv_ch, 4n]
        win = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, win, hp.conv_ch, 4, n), 1, 0, 2, 3));
        conv = ggml_silu(c, ggml_reshape_2d(c, ggml_ssm_conv(c, win, L.ssm_conv1d), hp.conv_ch, n));
        if (sh.n_out > 0) {
            ggml_tensor * o = ggml_get_rows(c, X, in.out_conv_idx);            // [conv_ch, 3*n_out]
            if (sh.to_pool) {
                ggml_build_forward_expand(gf, ggml_set_rows(c, mem.pconv[il], o, in.slots_conv));
            } else {
                ggml_build_forward_expand(gf, ggml_cpy(c, o, mem.conv[il]));
            }
        }
        }

        const size_t nb1 = conv->nb[1];
        ggml_tensor * q = ggml_view_4d(c, conv, S, H_k, n, 1, S * f4, nb1, nb1 * n, 0);
        ggml_tensor * k = ggml_view_4d(c, conv, S, H_k, n, 1, S * f4, nb1, nb1 * n, H_k * S * f4);
        ggml_tensor * v = ggml_view_4d(c, conv, S, H_v, n, 1, S * f4, nb1, nb1 * n, 2 * H_k * S * f4);
        q = l2(c, q, hp.eps);
        k = l2(c, k, hp.eps);

        ggml_tensor * o;
        if (sh.n_src > 0) {
            // a draft level: the kernel reads each token's starting state from the pool and writes
            // the new states back into it, with no f32 copies of either
            ggml_tensor * pool = ggml_reshape_4d(c, mem.pssm[il], S, S, H_v, mem.n_pool);
            o = ggml_gated_delta_net_tree_pool(c, q, k, v, g, beta, pool, in.tree, sh.n_stack);
        } else {
            o = ggml_gated_delta_net_tree(c, q, k, v, g, beta, mem.ssm[il], in.tree, sh.n_out, sh.n_stack);
        }
        ggml_tensor * attn = ggml_view_4d(c, o, S, H_v, n, 1, S * f4, S * H_v * f4, S * H_v * n * f4, 0);
        if (sh.n_out > 0 && sh.n_src == 0) {
            const int64_t D = (int64_t) S * S * H_v;
            ggml_tensor * so = ggml_view_2d(c, o, D, sh.n_out, D * f4, (size_t) S * H_v * n * f4);
            if (sh.to_pool) {
                ggml_build_forward_expand(gf, ggml_set_rows(c, mem.pssm[il], so, in.slots));
            } else {
                ggml_build_forward_expand(gf, ggml_cpy(c, so, ggml_reshape_2d(c, mem.ssm[il], D, 1)));
            }
        }
        ggml_tensor * normed = ggml_reshape_2d(c, rms(c, attn, L.ssm_norm, hp.eps), hp.d_inner, n);
        cur = mm(L.ssm_out, ggml_swiglu_split(c, z, normed));                  // rms(attn) * silu(z)
    } else {
        auto qkv3 = mm2({L.wq, L.wk, L.wv}, cur);
        ggml_tensor * qf = qkv3[0];                                            // [2*hd*n_head, n]
        ggml_tensor * Q  = ggml_view_3d(c, qf, hd, hp.n_head, n, 2 * hd * f4, qf->nb[1], 0);
        ggml_tensor * gate = ggml_view_3d(c, qf, hd, hp.n_head, n, 2 * hd * f4, qf->nb[1], hd * f4);
        gate = ggml_cont_2d(c, gate, hd * hp.n_head, n);
        Q = rms(c, Q, L.attn_q_norm, hp.eps);
        ggml_tensor * K = rms(c, ggml_view_3d(c, qkv3[1], hd, hp.n_head_kv, n, hd * f4, qkv3[1]->nb[1], 0), L.attn_k_norm, hp.eps);
        ggml_tensor * V = qkv3[2];                                             // [kv_dim, n]
        int sections[4];
        std::copy(hp.sections, hp.sections + 4, sections);
        Q = ggml_rope_multi(c, Q, in.pos, nullptr, hp.n_rot, sections, hp.rope_type, hp.n_ctx_orig,
                            hp.freq_base, hp.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);
        K = ggml_rope_multi(c, K, in.pos, nullptr, hp.n_rot, sections, hp.rope_type, hp.n_ctx_orig,
                            hp.freq_base, hp.freq_scale, 0.0f, 1.0f, 32.0f, 1.0f);
        Q = hadamard(c, mem.rot_k, Q);
        K = hadamard(c, mem.rot_k, K);
        V = hadamard(c, mem.rot_v, V);
        ggml_build_forward_expand(gf, ggml_set_rows(c, mem.k[il], ggml_reshape_2d(c, K, kv_dim, n), in.kv_idx));
        ggml_build_forward_expand(gf, ggml_set_rows(c, mem.v[il], V, in.kv_idx));
        ggml_tensor * kc = ggml_view_3d(c, mem.k[il], hd, hp.n_head_kv, sh.n_kv, ggml_row_size(mem.k[il]->type, hd), mem.k[il]->nb[1], 0);
        ggml_tensor * vc = ggml_view_3d(c, mem.v[il], hd, hp.n_head_kv, sh.n_kv, ggml_row_size(mem.v[il]->type, hd), mem.v[il]->nb[1], 0);
        ggml_tensor * fa = ggml_flash_attn_ext(c, ggml_permute(c, Q, 0, 2, 1, 3), ggml_permute(c, kc, 0, 2, 1, 3),
                                               ggml_permute(c, vc, 0, 2, 1, 3), in.mask, 1.0f / sqrtf((float) hd), 0.0f, 0.0f);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        fa = hadamard(c, mem.rot_v, ggml_reshape_2d(c, fa, hd * hp.n_head, n));
        cur = mm(L.wo, ggml_mul(c, fa, ggml_sigmoid(c, gate)));
    }

    cur = ggml_add(c, cur, res);
    res = cur;
    cur = rms(c, cur, L.attn_post_norm, hp.eps);
    auto gu = mm2({L.ffn_gate, L.ffn_up}, cur);
    cur = mm(L.ffn_down, ggml_swiglu_split(c, gu[0], gu[1]));
    return ggml_add(c, cur, res);
}

// --mtp-from: a draft without an MTP block (unsloth's UD files have none) takes layer n_layer of another GGUF of the
// same architecture, e.g. the residual's (a copy of the target's MTP block), into its own VRAM buffer. The engine
// builds its graphs from llama_layer fields, so appending the layer is all it needs.
static void attach_mtp(net_t & net, const std::string & path, ggml_backend_buffer_type_t buft) {
    llama_model & M = const_cast<llama_model &>(net.m());
    const int il = net.hp.n_layer;
    if ((int) M.layers.size() != il) DIE("--mtp-from: the draft already has %zu layers (an MTP block?)", M.layers.size());
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (!g) DIE("--mtp-from: cannot read %s", path.c_str());
    const std::string pre = "blk." + std::to_string(il) + ".";
    ggml_init_params ip = { 64*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<std::pair<ggml_tensor *, size_t>> src;   // tensor, file offset of its data
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        if (strncmp(name, pre.c_str(), pre.size()) != 0) continue;
        ggml_tensor * t = ggml_dup_tensor(ctx, ggml_get_tensor(meta, name));
        ggml_set_name(t, name);
        src.push_back({t, gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i)});
    }
    if (src.empty()) DIE("--mtp-from: %s has no %s* tensors", path.c_str(), pre.c_str());
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) DIE("--mtp-from: allocation failed");
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) DIE("--mtp-from: cannot open %s", path.c_str());
    std::vector<uint8_t> data;
    for (auto & [t, off] : src) {
        data.resize(ggml_nbytes(t));
        if (fseeko(f, (off_t) off, SEEK_SET) != 0 || fread(data.data(), 1, data.size(), f) != data.size()) DIE("--mtp-from: read failed");
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    fclose(f);
    auto get = [&](const char * s, bool required = true) {
        ggml_tensor * t = ggml_get_tensor(ctx, (pre + s).c_str());
        if (!t && required) DIE("--mtp-from: %s has no %s%s", path.c_str(), pre.c_str(), s);
        return t;
    };
    llama_layer L{};
    L.attn_norm              = get("attn_norm.weight");
    L.attn_post_norm         = get("post_attention_norm.weight");
    L.wq                     = get("attn_q.weight");
    L.wk                     = get("attn_k.weight");
    L.wv                     = get("attn_v.weight");
    L.wo                     = get("attn_output.weight");
    L.attn_q_norm            = get("attn_q_norm.weight");
    L.attn_k_norm            = get("attn_k_norm.weight");
    L.ffn_gate               = get("ffn_gate.weight");
    L.ffn_up                 = get("ffn_up.weight");
    L.ffn_down               = get("ffn_down.weight");
    L.nextn.eh_proj          = get("nextn.eh_proj.weight");
    L.nextn.enorm            = get("nextn.enorm.weight");
    L.nextn.hnorm            = get("nextn.hnorm.weight");
    L.nextn.shared_head_norm = get("nextn.shared_head_norm.weight", false);
    M.layers.push_back(L);
    fprintf(stderr, "mtp: block %d from %s (%zu tensors, %.0f MiB)\n", il, path.c_str(), src.size(),
            ggml_backend_buffer_get_size(buf) / 1048576.0);
    gguf_free(g);
    ggml_free(meta);   // ctx and buf stay: the draft uses them for the rest of the run
}

// the MTP block (layer n_layer) on hidden states h [n_embd, n] (after output_norm) and the next
// tokens' ids: its K/V go to the MTP cache; returns the normed state the lm_head reads
static ggml_tensor * mtp_block(ggml_context * c, ggml_cgraph * gf, const net_t & net, const memory_t & mem,
                               ggml_tensor * h, ggml_tensor * tok, const inputs_t & in, const shape_t & sh) {
    const hparams_t & hp = net.hp;
    const int il = hp.n_layer;
    const llama_layer & L = net.m().layers[il];
    ggml_tensor * e = ggml_get_rows(c, net.embd(), tok);
    ggml_tensor * x = ggml_concat(c, rms(c, e, L.nextn.enorm, hp.eps), rms(c, h, L.nextn.hnorm, hp.eps), 0);
    x = net.mm(c, L.nextn.eh_proj, L.nextn.eh_proj, x);
    x = build_layer(c, gf, net, mem, il, x, in, sh, nullptr);
    return rms(c, x, L.nextn.shared_head_norm ? L.nextn.shared_head_norm : net.m().output_norm, hp.eps);
}

struct mtp_inputs_t { inputs_t in; shape_t sh; std::vector<int32_t> pos; std::vector<int64_t> kv_idx; std::vector<ggml_fp16_t> mask; };

// rows at positions `pos` writing MTP cells `cell`, each seeing cells [0, prefix) and its `visible`
static mtp_inputs_t mtp_inputs(ggml_context * c, const memory_t & mem, const std::vector<int> & pos, const std::vector<int32_t> & cell,
                               int prefix, const std::vector<std::vector<int>> & visible) {
    mtp_inputs_t m;
    const int n = (int) pos.size();
    int hi = prefix;
    for (int i = 0; i < n; ++i) hi = std::max(hi, cell[i] + 1);
    m.sh = {};
    m.sh.n = n;
    m.sh.n_kv = kv_width(hi, mem.n_mtp);   // bucketed, as in shape_of
    GGML_ASSERT(hi <= mem.n_mtp);
    if (c) {   // nullptr: only the host values, for a cached graph
        auto input = [&](ggml_tensor * t) { ggml_set_input(t); return t; };
        m.in.pos    = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n));
        m.in.kv_idx = input(ggml_new_tensor_1d(c, GGML_TYPE_I64, n));
        m.in.mask   = input(ggml_new_tensor_2d(c, GGML_TYPE_F16, m.sh.n_kv, n));
    }
    m.pos.assign(4 * n, 0);
    for (int i = 0; i < n; ++i) m.pos[i] = m.pos[n + i] = m.pos[2 * n + i] = pos[i];
    m.kv_idx.assign(cell.begin(), cell.end());
    m.mask.assign((size_t) m.sh.n_kv * n, ggml_fp32_to_fp16(-INFINITY));
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int i = 0; i < n; ++i) {
        ggml_fp16_t * row = m.mask.data() + (size_t) i * m.sh.n_kv;
        std::fill(row, row + prefix, zero);
        for (int j : visible[i]) row[j] = zero;
    }
    return m;
}

// an input the graph does not use (the mask, when only the K/V writes are built) has no buffer
static void mtp_upload(const mtp_inputs_t & m) {
    if (m.in.pos->buffer)    upload(m.in.pos, m.pos);
    if (m.in.kv_idx->buffer) upload(m.in.kv_idx, m.kv_idx);
    if (m.in.mask->buffer)   upload(m.in.mask, m.mask);
}

static constexpr int GRAPH_MAX   = 32768;
static constexpr int HEAD_CHUNK  = 128;   // rows per lm_head chunk when only the argmax is kept

struct timing_t { double build = 0, alloc = 0, compute = 0; int calls = 0; };

// a forward's graph kept for the next call of the same shape: building it (~1.1 ms for the draft) and
// allocating it in the scheduler (~0.5 ms) leave the GPU idle, and level forwards repeat one shape. Every
// value of a batch reaches the graph through its inputs, so equal keys mean equal graphs. The allocation
// is reused only while the scheduler still holds it (net_t::sched_graph); --no-graph-cache: rebuild always
static bool g_graph_cache = true;
struct graph_cache_t {
    std::vector<uint8_t> arena;
    std::vector<int64_t> key;
    ggml_context * c = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * tok = nullptr, * nidx = nullptr, * mtp_hidx = nullptr, * x = nullptr;
    ggml_tensor * top_ids = nullptr, * top_lp = nullptr, * mtp_tok = nullptr, * mtp_guess = nullptr, * mtp_guess2 = nullptr;
    inputs_t in, mtp_in, mtp_in2;
    std::vector<ggml_tensor *> outs;
    long n_reused = 0, n_built = 0;
    // a scheduler of its own (level forwards): no other graph takes it, so the graph stays allocated and its CUDA
    // graph unchanged; otherwise the net's, shared with the chain and MTP-commit forwards
    ggml_backend_sched_t sched = nullptr;
    const void * sched_graph = nullptr;
};

static ggml_context * arena_ctx(std::vector<uint8_t> & arena, int max_nodes) {
    const size_t size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (arena.size() < size) arena.resize(size);
    ggml_init_params ip = { size, arena.data(), true };
    return ggml_init(ip);
}

// net.tok_embd_dev, when the embeddings are in pinned host memory the GPU can map
static void zero_copy_embd(net_t & net) {
    ggml_tensor * t = net.lm->tok_embd;
    if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || strcmp(ggml_backend_buffer_name(t->buffer), "CUDA_Host") != 0) return;
    ggml_backend_buffer_t buf = ggml_backend_cuda_buffer_from_host_ptr(0, t->data, ggml_nbytes(t));
    if (!buf) { fprintf(stderr, "draft: token embeddings not mapped into the GPU's address space; looked up on the CPU\n"); return; }
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * d = ggml_new_tensor(c, t->type, GGML_MAX_DIMS, t->ne);
    ggml_set_name(d, "tok_embd_zc");
    if (ggml_backend_tensor_alloc(buf, d, ggml_backend_buffer_get_base(buf)) != GGML_STATUS_SUCCESS) DIE("zero-copy embeddings");
    net.tok_embd_dev = d;
    fprintf(stderr, "draft: token embeddings read zero-copy from pinned host memory (%.0f MiB)\n", ggml_nbytes(t) / 1048576.0);
}

// the whole model as one graph through the scheduler (the draft, or a resident target).
// `gc.arena` holds the graph's tensors: the CUDA backend keys its captured graphs by the first node's
// address, so a forward rebuilt in the same arena with the same shapes replays its CUDA graph; with the
// graph cache the same graph is kept and only its inputs are uploaded again
// run once, ~2 ms into the next drafter forward over all the layers (from a helper thread, joined by
// g_after_launch_join), then cleared: the streamer's prefetch goes here so its bulk copies (~9 ms) overlap that
// forward's compute (~25 ms). They share the one H2D copy engine with the drafter's own uploads, which wait behind
// whatever is queued: issued before the forward they would delay its inputs, issued after it (the scheduler returns
// only when the forward is nearly done) the next forward's. The delay lets the forward's split inputs go first
static std::function<void()> g_after_launch;
static std::thread           g_after_launch_thread;
static void g_after_launch_join() {
    g_after_launch = nullptr;
    if (g_after_launch_thread.joinable()) g_after_launch_thread.join();
}

static result_t forward(net_t & net, const memory_t & mem, const batch_t & b, graph_cache_t & gc, timing_t * tm = nullptr) {
    const hparams_t & hp = net.hp;
    const llama_model & M = net.m();
    const shape_t sh = shape_of(b, mem);
    const int n = sh.n, nr = sh.nr;

    const double t0 = now_s();
    g_upload_async = true;
    // host-side values the inputs take, for a new graph or a cached one
    std::vector<int32_t> nslot;
    int n_n2 = 0, n_n3 = 0;
    if (net.noise) {
        std::vector<int64_t> np;
        // padding rows: -1, any column already on the GPU (their argmax is not used)
        auto at = [&](int r, int d) -> int64_t { return r >= nr - b.n_dummy ? -1 : b.pos[b.rows[r]] + d; };
        for (int r = 0; r < nr; ++r) np.push_back(at(r, 1));
        if (!b.mtp_cell.empty()) {
            n_n2 = (int) b.mtp_cell.size();
            for (int r = 0; r < nr; ++r) for (int j = 0; j < b.mtp_k; ++j) np.push_back(at(r, 2));
            if (!b.mtp_cell2.empty()) { n_n3 = nr; for (int r = 0; r < nr; ++r) np.push_back(at(r, 3)); }
        }
        nslot = net.noise->slots(np);
    }
    mtp_inputs_t mi, mi2;
    std::vector<int32_t> hidx;
    if (!b.mtp_cell.empty()) {
        const int K = b.mtp_k;
        GGML_ASSERT((int) b.mtp_cell.size() == K * nr);
        std::vector<int> mpos(K * nr);
        for (int r = 0; r < nr; ++r) for (int j = 0; j < K; ++j) { mpos[r * K + j] = b.pos[b.rows[r]] + 1; hidx.push_back(r); }
        mi = mtp_inputs(nullptr, mem, mpos, b.mtp_cell, b.mtp_prefix, b.mtp_visible);
        if (!b.mtp_cell2.empty()) {
            GGML_ASSERT(K == 1 && (int) b.mtp_cell2.size() == nr);
            std::vector<int> mpos2(nr);
            for (int r = 0; r < nr; ++r) mpos2[r] = b.pos[b.rows[r]] + 2;
            mi2 = mtp_inputs(nullptr, mem, mpos2, b.mtp_cell2, b.mtp_prefix, b.mtp_visible2);
        }
    }
    // everything that decides the graph's structure, and the tensors it captures that can be replaced
    const std::vector<int64_t> key = {sh.n, sh.n_kv, sh.n_out, sh.n_src, sh.n_stack, sh.nr, sh.to_pool, b.topk, b.mtp_k,
        (int64_t) b.mtp_cell.size(), (int64_t) b.mtp_cell2.size(), mi.sh.n_kv, mi2.sh.n_kv, (int64_t) nslot.size(),
        g_noise.cand(), g_noise.dtop_k, g_dist != nullptr, (int64_t) (intptr_t) net.out(), (int64_t) (intptr_t) net.lora,
        (int64_t) (intptr_t) (net.noise ? net.noise->tab : nullptr)};
    ggml_backend_sched_t sched = gc.sched ? gc.sched : net.sched;
    const void *& sched_graph  = gc.sched ? gc.sched_graph : net.sched_graph;
    const bool reuse = g_graph_cache && gc.c && gc.key == key && sched_graph == &gc;

    ggml_context * c = nullptr;
    ggml_cgraph * gf = nullptr;
    inputs_t in;
    ggml_tensor * tok = nullptr, * nidx = nullptr, * x = nullptr, * mtp_hidx = nullptr;
    std::vector<ggml_tensor *> outs;
    ggml_tensor * top_ids = nullptr, * top_lp = nullptr;
    ggml_tensor * mtp_tok = nullptr, * mtp_guess = nullptr, * mtp_guess2 = nullptr;
    if (reuse) {
        c = gc.c; gf = gc.gf; in = gc.in; tok = gc.tok; nidx = gc.nidx; x = gc.x; mtp_hidx = gc.mtp_hidx; outs = gc.outs;
        top_ids = gc.top_ids; top_lp = gc.top_lp; mtp_tok = gc.mtp_tok; mtp_guess = gc.mtp_guess; mtp_guess2 = gc.mtp_guess2;
        mi.in = gc.mtp_in; mi2.in = gc.mtp_in2;
        gc.n_reused++;
    } else {
    if (sched_graph) { ggml_backend_sched_reset(sched); sched_graph = nullptr; }
    if (gc.c) { ggml_free(gc.c); gc.c = nullptr; }
    c = arena_ctx(gc.arena, GRAPH_MAX);
    gf = ggml_new_graph_custom(c, GRAPH_MAX, false);

    auto input = [&](ggml_tensor * t) { ggml_set_input(t); return t; };
    tok = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, n));
    in.pos      = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n));
    in.kv_idx   = input(ggml_new_tensor_1d(c, GGML_TYPE_I64, n));
    in.mask     = input(ggml_new_tensor_2d(c, GGML_TYPE_F16, sh.n_kv, n));
    in.tree     = input(ggml_new_tensor_2d(c, GGML_TYPE_I32, 4, n));
    in.conv_idx = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, 4 * n));
    in.rows     = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, nr));
    // --temp: noise columns for each row's next position, and the MTP guesses' (+2, +3)
    ggml_tensor * nidx2 = nullptr, * nidx3 = nullptr;
    if (net.noise) {
        nidx = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t) nslot.size()));
        if (n_n2) nidx2 = ggml_view_1d(c, nidx, n_n2, (size_t) nr * sizeof(int32_t));
        if (n_n3) nidx3 = ggml_view_1d(c, nidx, n_n3, (size_t) (nr + n_n2) * sizeof(int32_t));
    }
    auto noised = [&](ggml_tensor * lg, ggml_tensor * idx) {
        return idx ? ggml_add(c, lg, ggml_get_rows(c, net.noise->tab, idx)) : lg;
    };
    if (sh.n_src > 0) {
        in.src_conv = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, 3 * sh.n_src));
    }
    if (sh.n_out > 0) {
        in.out_conv_idx = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, 3 * sh.n_out));
        if (sh.to_pool) {
            if (sh.n_src == 0) in.slots = input(ggml_new_tensor_1d(c, GGML_TYPE_I64, sh.n_out));  // else written in-kernel
            in.slots_conv = input(ggml_new_tensor_1d(c, GGML_TYPE_I64, 3 * sh.n_out));
        }
    }

    x = ggml_get_rows(c, net.embd(), tok);
    for (int il = 0; il < hp.n_layer; ++il) {
        if (&net == g_skip_net && g_draft_skip[il]) continue;
        x = build_layer(c, gf, net, mem, il, x, in, sh, nullptr);
    }
    x = ggml_get_rows(c, rms(c, x, M.output_norm, hp.eps), in.rows);           // [n_embd, nr]

    ggml_tensor * probs = nullptr;
    ggml_tensor * mtp_src = nullptr;   // what the MTP block's token is the argmax / top-k of
    if (b.topk == 0) {
        for (int r0 = 0; r0 < nr; r0 += HEAD_CHUNK) {
            const int rn = std::min(HEAD_CHUNK, nr - r0);
            ggml_tensor * xr = ggml_view_2d(c, x, hp.n_embd, rn, x->nb[1], r0 * x->nb[1]);
            ggml_tensor * am = net.tok_of(c, ggml_argmax(c, noised(net.mm(c, M.output, net.out(), xr),
                                                                   nidx ? ggml_view_1d(c, nidx, rn, (size_t) r0 * sizeof(int32_t)) : nullptr)));
            ggml_set_output(am);
            ggml_build_forward_expand(gf, am);
            outs.push_back(am);
        }
    } else {
        if (g_noise.cand()) {
            // raw logits of the top candidates; the mask, noise and ranking are applied on the host. `probs`
            // stands in for the MTP block's argmax / top-k only, for which logits do as well
            probs   = net.mm(c, M.output, net.out(), x);                                   // [V, nr] logits
            top_ids = ggml_top_k(c, probs, std::max(b.topk, g_noise.dtop_k));
            top_lp  = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, probs->ne[0], nr), top_ids);
            // the MTP block is given the noised argmax over the whole (cut) vocab: no mask, it is only a guess
            mtp_src = noised(probs, nidx ? ggml_view_1d(c, nidx, nr, 0) : nullptr);
        } else {
            probs = ggml_soft_max(c, noised(net.mm(c, M.output, net.out(), x),
                                            nidx ? ggml_view_1d(c, nidx, nr, 0) : nullptr));      // [V, nr]
            top_ids = ggml_top_k(c, probs, b.topk);                                     // [k, nr]
            top_lp  = ggml_log(c, ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, probs->ne[0], nr), top_ids));
        }
        if (!mtp_src) mtp_src = probs;
        ggml_set_output(top_ids);
        ggml_set_output(top_lp);
        ggml_build_forward_expand(gf, top_ids);
        ggml_build_forward_expand(gf, top_lp);
        if (g_dist) ggml_set_output(x);
    }
    if (!b.mtp_cell.empty()) {
        const int K = b.mtp_k;
        GGML_ASSERT(probs);
        {
            std::vector<int> mpos(K * nr);
            for (int r = 0; r < nr; ++r) for (int j = 0; j < K; ++j) mpos[r * K + j] = b.pos[b.rows[r]] + 1;
            mi.in = mtp_inputs(c, mem, mpos, b.mtp_cell, b.mtp_prefix, b.mtp_visible).in;
        }
        ggml_tensor * hx = x;
        if (K == 1) {
            mtp_tok = net.tok_of(c, ggml_argmax(c, mtp_src));                          // [nr]
        } else {
            mtp_tok  = net.tok_of(c, ggml_reshape_1d(c, ggml_cont(c, ggml_top_k(c, mtp_src, K)), K * nr));  // [K * nr], any order per row
            mtp_hidx = input(ggml_new_tensor_1d(c, GGML_TYPE_I32, K * nr));
            hx = ggml_get_rows(c, x, mtp_hidx);
        }
        ggml_tensor * hm = mtp_block(c, gf, net, mem, hx, mtp_tok, mi.in, mi.sh);
        mtp_guess = net.tok_of(c, ggml_argmax(c, noised(net.mm(c, M.output, net.out(), hm), nidx2)));
        ggml_set_output(mtp_tok);
        ggml_set_output(mtp_guess);
        ggml_build_forward_expand(gf, mtp_guess);
        if (!b.mtp_cell2.empty()) {
            // as stock llama.cpp chains it: the block's normed output stands in for the hidden state
            std::vector<int> mpos2(nr);
            for (int r = 0; r < nr; ++r) mpos2[r] = b.pos[b.rows[r]] + 2;
            mi2.in = mtp_inputs(c, mem, mpos2, b.mtp_cell2, b.mtp_prefix, b.mtp_visible2).in;
            ggml_tensor * hm2 = mtp_block(c, gf, net, mem, hm, mtp_guess, mi2.in, mi2.sh);
            mtp_guess2 = net.tok_of(c, ggml_argmax(c, noised(net.mm(c, M.output, net.out(), hm2), nidx3)));
            ggml_set_output(mtp_guess2);
            ggml_build_forward_expand(gf, mtp_guess2);
        }
    }
    gc.c = c; gc.gf = gf; gc.key = key; gc.in = in; gc.tok = tok; gc.nidx = nidx; gc.x = x; gc.mtp_hidx = mtp_hidx; gc.outs = outs;
    gc.top_ids = top_ids; gc.top_lp = top_lp; gc.mtp_tok = mtp_tok; gc.mtp_guess = mtp_guess; gc.mtp_guess2 = mtp_guess2;
    gc.mtp_in = mi.in; gc.mtp_in2 = mi2.in;
    gc.n_built++;
    }
    const double t1 = now_s();

    if (!reuse) {
        if (g_gpu_async) {
            // inputs in VRAM, written by set_tensor on the compute stream: no CPU split copying them over first
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                ggml_tensor * nd = ggml_graph_node(gf, i);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    ggml_tensor * sr = nd->src[j];
                    if (sr && (sr->flags & GGML_TENSOR_FLAG_INPUT) && !sr->buffer) ggml_backend_sched_set_tensor_backend(sched, sr, g_gpu_async);
                }
            }
        }
        if (!ggml_backend_sched_alloc_graph(sched, gf)) DIE("graph allocation failed");
        sched_graph = &gc;
        if (gc.sched && gc.n_built == 1) {
            fprintf(stderr, "draft: level forwards on their own scheduler (%.1f MiB compute buffer)\n",
                    ggml_backend_sched_get_buffer_size(sched, ggml_backend_sched_get_backend(sched, 0)) / 1048576.0);
        }
    }
    const double t2 = now_s();

    upload(tok, b.tok);
    upload_all(in, host_inputs(b, sh));
    if (mtp_tok) mtp_upload(mi);
    if (mtp_guess2) mtp_upload(mi2);
    if (mtp_hidx) upload(mtp_hidx, hidx);
    // candidate mode ranks on the host, so a forward without MTP rows leaves the noise columns unused
    if (nidx && nidx->buffer) upload(nidx, nslot);
    g_upload_async = false;
    if (g_after_launch && ggml_graph_n_nodes(gf) >= 1000 && !g_after_launch_thread.joinable()) {
        g_after_launch_thread = std::thread([f = std::move(g_after_launch)] {
            std::this_thread::sleep_for(std::chrono::microseconds(2000));
            f();
        });
        g_after_launch = nullptr;
    }
    if (ggml_backend_sched_graph_compute_async(sched, gf) != GGML_STATUS_SUCCESS) DIE("compute failed");
    ggml_backend_sched_synchronize(sched);

    result_t r;
    if (b.topk == 0) {
        r.argmax.resize(nr);
        for (size_t i = 0; i < outs.size(); ++i) {
            ggml_backend_tensor_get(outs[i], r.argmax.data() + i * HEAD_CHUNK, 0, ggml_nbytes(outs[i]));
        }
    } else {
        if (g_noise.cand()) {
            // per row: the draft's kept set, ranked by l + T g, as log-probs over the kept set (b.topk of them)
            const int KD = (int) top_ids->ne[0];
            std::vector<int32_t> ci((size_t) KD * nr);
            std::vector<float>   cv((size_t) KD * nr);
            ggml_backend_tensor_get(top_ids, ci.data(), 0, ci.size() * sizeof(int32_t));
            ggml_backend_tensor_get(top_lp,  cv.data(), 0, cv.size() * sizeof(float));
            r.top_ids.assign((size_t) b.topk * nr, 0);
            r.top_lp.assign((size_t) b.topk * nr, -INFINITY);
            std::vector<std::pair<float, int32_t>> cc;
            std::vector<std::pair<float, int32_t>> sc;
            for (int row = 0; row < nr; ++row) {
                cc.clear();
                for (int j = 0; j < KD; ++j) cc.push_back({cv[(size_t) row * KD + j], ci[(size_t) row * KD + j]});
                keep_set(cc, g_noise.dtop_k, g_noise.dtop_p, g_noise.T);
                const int64_t pos = b.pos[b.rows[row]] + 1;
                if (g_relax) {
                    if (r.dkept.size() != (size_t) nr) r.dkept.assign(nr, {});
                    for (const auto & [l, idx] : cc) {
                        const int32_t t = net.head ? net.head_tok[idx] : idx;
                        r.dkept[row].push_back({l, t, g_noise.at(pos, t)});
                    }
                }
                sc.clear();
                for (const auto & [l, idx] : cc) {
                    sc.push_back({g_noise.blind ? l / g_noise.T : l + g_noise.at(pos, net.head ? net.head_tok[idx] : idx), idx});
                }
                std::sort(sc.begin(), sc.end(), std::greater<>());
                double z = 0;
                for (const auto & x : sc) z += exp((double) (x.first - sc[0].first));
                const float lz = sc[0].first + (float) log(z);
                for (int j = 0; j < std::min<int>(b.topk, (int) sc.size()); ++j) {
                    r.top_ids[(size_t) row * b.topk + j] = sc[j].second;
                    r.top_lp[(size_t) row * b.topk + j]  = sc[j].first - lz;
                }
            }
        } else {
            r.top_ids.resize((size_t) b.topk * nr);
            r.top_lp.resize((size_t) b.topk * nr);
            ggml_backend_tensor_get(top_ids, r.top_ids.data(), 0, ggml_nbytes(top_ids));
            ggml_backend_tensor_get(top_lp,  r.top_lp.data(),  0, ggml_nbytes(top_lp));
        }
        if (g_dist) {
            r.raw_lp = r.top_lp;
            r.h.resize((size_t) hp.n_embd * nr);
            ggml_backend_tensor_get(x, r.h.data(), 0, r.h.size() * sizeof(float));
        }
        if (g_draft_temp != 1.0f || g_draft_temp_tie >= 0) sharpen_top_lp(r.top_lp, b.topk, g_draft_temp);
        if (net.head) for (int32_t & t : r.top_ids) t = net.head_tok[t];
    }
    if (mtp_tok) {
        r.mtp_tok.resize(b.mtp_cell.size());
        r.mtp_guess.resize(b.mtp_cell.size());
        ggml_backend_tensor_get(mtp_tok,   r.mtp_tok.data(),   0, ggml_nbytes(mtp_tok));
        ggml_backend_tensor_get(mtp_guess, r.mtp_guess.data(), 0, ggml_nbytes(mtp_guess));
    }
    if (mtp_guess2) {
        r.mtp_guess2.resize(b.mtp_cell2.size());
        ggml_backend_tensor_get(mtp_guess2, r.mtp_guess2.data(), 0, ggml_nbytes(mtp_guess2));
    }
    const double t3 = now_s();
    if (!g_graph_cache) {
        ggml_backend_sched_reset(sched);
        sched_graph = nullptr;
        ggml_free(c);
        gc.c = nullptr;
    }
    if (tm) { tm->build += t1 - t0; tm->alloc += t2 - t1; tm->compute += t3 - t2; tm->calls++; }
    return r;
}

// ---------------------------------------------------------------------------------------------
// the target with its weights in pinned host memory: one graph per layer, each layer's weights
// copied into one of `n_slots` VRAM slots on a copy stream while earlier layers compute, so
// the forward costs max(transfer, compute) instead of their sum. The lm_head streams the same
// way in row chunks, each producing its own argmax and maximum.

struct streamer_t {
    net_t &          net;
    const memory_t & mem;
    ggml_backend_t   compute = nullptr, copy = nullptr;
    int              n_max = 0;      // most tokens per forward

    struct piece_t { const void * host; ggml_tensor * dev; size_t bytes; };
    std::vector<std::vector<piece_t>> units;   // n_layer layers, then the head chunks
    std::vector<ggml_tensor *> head;           // staged head chunk per unit after the layers
    std::vector<int64_t>       head_row0;
    staged_t                   staged;
    // units with something to copy, in order, and each unit's slot (-1: resident, nothing to
    // copy); slots go round the copied units only, so resident layers do not shorten how far
    // ahead the copy stream runs
    std::vector<int>           copied, slot_of;
    std::vector<ggml_backend_buffer_t> slots;
    ggml_backend_buffer_t              resident_buf = nullptr;
    // every unit's streamed pieces, with a device tensor per slot (src: the layer's host tensor, the key
    // of `staged`; nullptr for a head chunk)
    struct spiece_t { const ggml_tensor * src; const void * host; size_t bytes; std::vector<ggml_tensor *> dev; };
    std::vector<std::vector<spiece_t>> all;
    std::vector<bool> static_res;               // --resident layers: in resident_buf for good
    // --elastic: layers whose weights sit in the cache's unused cells (the tail of every attention
    // layer's K and V, past what the sequence can reach), each piece's tensor in tail_dev
    std::vector<bool> tail_on;
    std::vector<std::vector<ggml_tensor *>> tail_dev;
    std::vector<std::vector<std::vector<ggml_tensor *>>> tail_parts;   // each piece's row parts
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> tail_split;   // this layout's entries in g_split
    ggml_context * tctx = nullptr;
    int tail_bound = -1;                         // the cell bound the current tail layout was made for
    int tail_lo = INT_MAX;                       // lowest cell holding a weight (INT_MAX: none)
    int n_tail = 0;
    std::vector<ggml_backend_event_t>  ev_copied, ev_free;
    ggml_context * wctx = nullptr;
    // copied units whose copies prefetch() issued ahead of the next forward (0: none)
    int prefetched = 0;

    // persistent device tensors: activations, inputs, head outputs
    ggml_context * pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_tensor *x[2], *xr, *pos, *kv_idx, *mask, *tree, *conv_idx, *out_conv_idx, *rows, *am, *val, *nidx;
    ggml_tensor *cid = nullptr, *cval = nullptr;   // --top-k: each head chunk's top-k per row
    int cand_max = 0;   // the largest top-k a forward may use (set before init); 0: no candidate mode

    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> arena;
    timing_t tm;
    // --check-serial: also the top-2 logit gap of the last forward's first row
    bool want_gap = false;
    float gap = 0;
    std::vector<float> logits0;
    // --residual-head: the draft's lm_head (in VRAM), which the streamed lm_head is a residual over
    ggml_tensor * head_base = nullptr;
    // the head rows' tokens when both heads are stored permuted (net_t::view_head); empty: row = token
    std::vector<int32_t> perm;
    int32_t tok_of_row(int64_t r) const { return perm.empty() ? (int32_t) r : perm[r]; }
    std::vector<std::vector<kept_t>> kept_rows;   // SPX_RELAX_DUMP: the last sampled forward's kept sets, by output row
    // rows of V logits in head-row order, in place to token order
    void unpermute(std::vector<float> & l) const {
        if (perm.empty()) return;
        const size_t V = perm.size();
        std::vector<float> row(V);
        for (size_t o = 0; o + V <= l.size(); o += V) {
            for (size_t i = 0; i < V; ++i) row[perm[i]] = l[o + i];
            std::copy(row.begin(), row.end(), l.begin() + o);
        }
    }
    // the last forward's full logits (--kl-base, --accept-ratio): its first nr rows, in token order
    void get_full(std::vector<float> & l, size_t nr) const {
        l.resize(nr * ggml_nelements(lg0));
        ggml_backend_tensor_get(lgall, l.data(), 0, l.size() * sizeof(float));
        unpermute(l);
    }
    // --kl-base: every output row's full logits (set n_full before init)
    int n_full = 0;
    ggml_tensor * lgall = nullptr;
    ggml_tensor * lg0 = nullptr;  // row 0's logits, all chunks
    // DFlash drafting (llama-specexec-ddtree): the inputs of these layers for every token of a forward,
    // [n_embd, n_max] per layer in feat (set feat_layers before init)
    std::vector<int> feat_layers;
    ggml_tensor * feat = nullptr;

    // n_resident layers (n_resident < 0: as many as fit in `budget` bytes, less what the streamer
    // allocates for itself) are copied into VRAM once and never streamed
    void init(ggml_backend_dev_t dev, int n_slots, int n_max_, int n_resident = 0, size_t budget = 0) {
        n_max = n_max_;
        const hparams_t & hp = net.hp;
        const llama_model & M = net.m();
        compute = ggml_backend_dev_init(dev, nullptr);
        copy    = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        const size_t align = 256;

        // streamed weights per layer: those llama.cpp put in host memory
        std::vector<std::vector<ggml_tensor *>> host_w(hp.n_layer);
        for (const auto & [name, t] : M.tensors_by_name) {
            int il = -1;
            if (sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0 || il >= hp.n_layer) continue;
            if (t->buffer && ggml_backend_buffer_is_host(t->buffer) && !net.shared_w.count(t)) host_w[il].push_back(t);
        }
        std::vector<size_t> layer_bytes(hp.n_layer, 0);
        for (int il = 0; il < hp.n_layer; ++il) {
            for (ggml_tensor * t : host_w[il]) layer_bytes[il] += GGML_PAD(ggml_nbytes(t), align);
        }
        const size_t slot_size = *std::max_element(layer_bytes.begin(), layer_bytes.end());
        // a head tied to the embedding stays where llama.cpp put it (resident): one chunk, no copy
        const bool head_streamed = ggml_backend_buffer_is_host(M.output->buffer);
        const size_t row_bytes  = M.output->nb[1];
        const int64_t chunk_rows = head_streamed ? std::max<int64_t>(1, slot_size / row_bytes) : M.output->ne[1];
        const int n_chunks = (int) ((M.output->ne[1] + chunk_rows - 1) / chunk_rows);

        // the persistent buffers' size does not depend on residency; ~32 MiB, allowed for here
        const size_t own = (size_t) n_slots * slot_size + ((size_t) 64 << 20);
        const std::vector<int> res = resident_layers(layer_bytes, n_resident, budget > own ? budget - own : 0);
        std::vector<bool> is_res(hp.n_layer, false);
        size_t resident_bytes = 0;
        for (int il : res) { is_res[il] = true; resident_bytes += layer_bytes[il]; }

        ggml_init_params ip = { ggml_tensor_overhead() * (hp.n_layer * 16 + n_chunks + 8) * (n_slots + 2), nullptr, true };
        wctx = ggml_init(ip);
        for (int s = 0; s < n_slots; ++s) {
            slots.push_back(ggml_backend_buft_alloc_buffer(buft, slot_size));
            if (!slots.back()) DIE("cannot allocate a %.0f MiB staging slot", slot_size / 1048576.0);
            ev_copied.push_back(ggml_backend_event_new(dev));
            ev_free.push_back(ggml_backend_event_new(dev));
        }
        if (resident_bytes > 0) {
            resident_buf = ggml_backend_buft_alloc_buffer(buft, resident_bytes);
            if (!resident_buf) DIE("cannot allocate %.0f MiB for resident layers", resident_bytes / 1048576.0);
        }
        // every streamed piece gets a tensor in each slot, at the same offset (a unit's pieces are laid
        // out from the slot's start), so relayout() can move a unit to another slot without copying
        auto in_slots = [&](ggml_tensor * like, size_t off) {
            std::vector<ggml_tensor *> per(n_slots);
            for (int s = 0; s < n_slots; ++s) {
                per[s] = ggml_dup_tensor(wctx, like);
                ggml_set_name(per[s], like->name);
                ggml_backend_tensor_alloc(slots[s], per[s], (char *) ggml_backend_buffer_get_base(slots[s]) + off);
            }
            return per;
        };
        all.resize(hp.n_layer);
        static_res = is_res;
        size_t res_off = 0;
        for (int il = 0; il < hp.n_layer; ++il) {
            size_t off = 0;
            for (ggml_tensor * t : host_w[il]) {
                if (is_res[il]) {  // one copy now; the unit stays empty
                    ggml_tensor * d = ggml_dup_tensor(wctx, t);
                    ggml_set_name(d, t->name);
                    staged[t] = d;
                    ggml_backend_tensor_alloc(resident_buf, d, (char *) ggml_backend_buffer_get_base(resident_buf) + res_off);
                    res_off += GGML_PAD(ggml_nbytes(t), align);
                    ggml_backend_tensor_set(d, t->data, 0, ggml_nbytes(t));
                } else {
                    all[il].push_back({t, t->data, ggml_nbytes(t), in_slots(t, off)});
                    off += GGML_PAD(ggml_nbytes(t), align);
                }
            }
        }
        for (int j = 0; j < n_chunks; ++j) {
            if (!head_streamed) {
                head.push_back(M.output);
                head_row0.push_back(0);
                all.push_back({});
                continue;
            }
            const int64_t r0 = j * chunk_rows, rn = std::min<int64_t>(chunk_rows, M.output->ne[1] - r0);
            ggml_tensor * like = ggml_new_tensor_2d(wctx, M.output->type, M.output->ne[0], rn);
            head.push_back(nullptr);
            head_row0.push_back(r0);
            all.push_back({{nullptr, (const char *) M.output->data + r0 * row_bytes, (size_t) rn * row_bytes, in_slots(like, 0)}});
        }
        tail_on.assign(hp.n_layer, false);
        tail_dev.assign(hp.n_layer, {});
        tail_parts.assign(hp.n_layer, {});
        relayout();

        ggml_init_params pp = { ggml_tensor_overhead() * 21, nullptr, true };
        pctx = ggml_init(pp);
        x[0]         = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) hp.n_embd * n_max);
        x[1]         = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) hp.n_embd * n_max);
        xr           = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) hp.n_embd * n_max);
        pos          = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, 4 * n_max);
        kv_idx       = ggml_new_tensor_1d(pctx, GGML_TYPE_I64, n_max);
        mask         = ggml_new_tensor_1d(pctx, GGML_TYPE_F16, (int64_t) mem.n_ctx * n_max);
        tree         = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, 4 * n_max);
        conv_idx     = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, 4 * n_max);
        out_conv_idx = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, 3);
        rows         = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_max);
        nidx         = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, n_max);
        if (cand_max > 0) {
            cid  = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, (int64_t) n_chunks * n_max * cand_max);
            cval = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) n_chunks * n_max * cand_max);
        }
        am           = ggml_new_tensor_1d(pctx, GGML_TYPE_I32, (int64_t) n_chunks * n_max);
        val          = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) n_chunks * n_max);
        lg0          = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, head_row0.back() + head.back()->ne[1]);
        if (n_full > 0) lgall = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (head_row0.back() + head.back()->ne[1]) * n_full);
        if (!feat_layers.empty()) feat = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, (int64_t) hp.n_embd * n_max * feat_layers.size());
        pbuf = ggml_backend_alloc_ctx_tensors_from_buft(pctx, buft);
        if (!pbuf) DIE("cannot allocate the streamer's buffers");
        galloc = ggml_gallocr_new(buft);
        std::string ids;
        for (int il : res) ids += (ids.empty() ? "" : ",") + std::to_string(il);
        fprintf(stderr, "streamer: %d slots of %.0f MiB, lm_head in %d chunks%s, %.0f MiB of buffers; "
                "%zu of %d layers resident (%.0f MiB%s%s)\n", n_slots, slot_size / 1048576.0, n_chunks,
                head_streamed ? "" : " (resident)", ggml_backend_buffer_get_size(pbuf) / 1048576.0,
                res.size(), hp.n_layer, resident_bytes / 1048576.0, ids.empty() ? "" : ": ", ids.c_str());
    }

    // units, the copy order and each copied unit's slot (round-robin over the copied units), and the
    // weight each layer tensor maps to, from all / static_res / tail_on. Call with both streams idle
    void relayout() {
        const int L = net.hp.n_layer, U = (int) all.size(), K = (int) slots.size();
        prefetched = 0;   // the slots may now be assigned to other units: the next forward copies again
        units.assign(U, {});
        copied.clear();
        slot_of.assign(U, -1);
        for (int u = 0; u < U; ++u) {
            if (all[u].empty()) continue;   // a resident head, or a --resident layer
            if (u < L && tail_on[u]) {
                for (size_t i = 0; i < all[u].size(); ++i) staged[all[u][i].src] = tail_dev[u][i];
                continue;
            }
            const int s = (int) copied.size() % K;
            slot_of[u] = s;
            copied.push_back(u);
            for (const spiece_t & p : all[u]) {
                units[u].push_back({p.host, p.dev[s], p.bytes});
                if (p.src) staged[p.src] = p.dev[s];
            }
            if (u >= L) head[u - L] = all[u][0].dev[s];
        }
    }

    // --elastic: as many streamed layers as fit in the cache cells from `bound` on (in every attention
    // layer's K and V) are kept there instead of streamed. The caller guarantees no forward reads or
    // writes a cell at or past tail_lo until the next call. Layers are taken in an order whose every
    // prefix is spread over the model. A matrix goes, largest first, into the tail with the most room,
    // packed from its end downward; what does not fit continues in the next tail, as a separate run of
    // rows (an FFN matrix is about half a tail at 57k). Placement is deterministic in the tails' sizes,
    // so a layer whose placement survives a new bound keeps its data (no copy)
    int set_tail(int bound) {
        const int L = net.hp.n_layer;
        bound = std::min(bound, mem.n_ctx);
        if (bound == tail_bound) return tail_lo;
        ggml_backend_synchronize(compute);
        ggml_backend_synchronize(copy);
        struct region_t { ggml_tensor * kv; size_t lo, hi; };
        std::vector<region_t> regs;
        for (int il = 0; il < L; ++il) {
            for (ggml_tensor * kv : {mem.k[il], mem.v[il]}) {
                if (kv && (size_t) bound * kv->nb[1] < ggml_nbytes(kv)) regs.push_back({kv, (size_t) bound * kv->nb[1], ggml_nbytes(kv)});
            }
        }
        std::vector<int> prio;   // every prefix spread over the model
        std::vector<bool> seen(L, false);
        for (int k = 1; k <= L; ++k) {
            for (int il : spread(k, L)) if (!seen[il]) { seen[il] = true; prio.push_back(il); }
        }
        struct part_t { ggml_tensor * kv; size_t off; int64_t r0, r1; };
        std::vector<std::vector<std::vector<part_t>>> loc(L);   // layer, piece, parts
        const size_t min_part = 4u << 20;
        for (int il : prio) {
            if (all[il].empty()) continue;
            std::vector<size_t> order(all[il].size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return all[il][a].bytes > all[il][b].bytes; });
            std::vector<region_t> trial = regs;
            std::vector<std::vector<part_t>> got(all[il].size());
            bool ok = true;
            for (size_t i : order) {
                const ggml_tensor * t = all[il][i].src;
                const size_t rb = t->nb[1];
                int64_t r = 0;
                while (ok && r < t->ne[1]) {
                    int best = -1;
                    for (int g = 0; g < (int) trial.size(); ++g) {
                        if (best < 0 || trial[g].hi - trial[g].lo > trial[best].hi - trial[best].lo) best = g;
                    }
                    const size_t room = best < 0 ? 0 : trial[best].hi - trial[best].lo;
                    const int64_t left = t->ne[1] - r;
                    // rows that fit after aligning the start down to 256 bytes
                    int64_t take = room >= 256 ? std::min<int64_t>(left, (int64_t) ((room - 255) / rb)) : 0;
                    if (take < left && (size_t) take * rb < min_part) take = 0;
                    if (take <= 0) { ok = false; break; }
                    trial[best].hi = (trial[best].hi - (size_t) take * rb) & ~(size_t) 255;
                    got[i].push_back({trial[best].kv, trial[best].hi, r, r + take});
                    r += take;
                }
                if (!ok) break;
            }
            if (!ok) break;
            regs = trial;
            loc[il] = got;
        }
        // tensors for the new layout; data is copied only where a layer was not already in place
        ggml_init_params ip = { ggml_tensor_overhead() * (L * 16 * 4 + 8), nullptr, true };
        ggml_context * nctx = ggml_init(ip);
        std::vector<std::vector<ggml_tensor *>> ndev(L);
        std::vector<std::vector<std::vector<ggml_tensor *>>> nparts(L);
        int lo = INT_MAX, n = 0;
        size_t copied_bytes = 0;
        for (const auto & [w, parts] : tail_split) g_split.erase(w);
        tail_split.clear();
        for (int il = 0; il < L; ++il) {
            if (loc[il].empty()) continue;
            bool same = tail_on[il];
            for (size_t i = 0; same && i < loc[il].size(); ++i) {
                same = tail_parts[il][i].size() == loc[il][i].size();
                for (size_t j = 0; same && j < loc[il][i].size(); ++j) {
                    same = tail_parts[il][i][j]->data == (char *) loc[il][i][j].kv->data + loc[il][i][j].off &&
                           tail_parts[il][i][j]->ne[1] == loc[il][i][j].r1 - loc[il][i][j].r0;
                }
            }
            for (size_t i = 0; i < loc[il].size(); ++i) {
                const ggml_tensor * t = all[il][i].src;
                std::vector<ggml_tensor *> ps;
                for (const part_t & q : loc[il][i]) {
                    ggml_tensor * d = ggml_new_tensor_2d(nctx, t->type, t->ne[0], q.r1 - q.r0);
                    ggml_set_name(d, t->name);
                    ggml_backend_tensor_alloc(mem.buf, d, (char *) q.kv->data + q.off);
                    if (!same) {
                        ggml_backend_tensor_set(d, (const char *) all[il][i].host + q.r0 * t->nb[1], 0, ggml_nbytes(d));
                        copied_bytes += ggml_nbytes(d);
                    }
                    ps.push_back(d);
                    lo = std::min(lo, (int) (q.off / q.kv->nb[1]));
                }
                ggml_tensor * whole = ps[0];
                if (ps.size() > 1) {   // a placeholder standing for the stacked parts
                    whole = ggml_dup_tensor(nctx, t);
                    ggml_set_name(whole, t->name);
                    g_split[whole] = ps;
                    tail_split[whole] = ps;
                }
                ndev[il].push_back(whole);
                nparts[il].push_back(ps);
            }
            ++n;
        }
        // cells that held weights and are now below the new ones: attention reads whole KV_BUCKET widths
        // and only masks unused cells, so weight bytes left there (NaN or inf as q8_0/f16 scales) would
        // poison the softmax once the sequence's width reaches them. Cells below the old tail hold KV
        if (tail_lo != INT_MAX) {
            for (int il = 0; il < L; ++il) {
                for (ggml_tensor * kv : {mem.k[il], mem.v[il]}) {
                    if (!kv) continue;
                    size_t hi = ggml_nbytes(kv);
                    for (const region_t & g : regs) if (g.kv == kv) hi = g.hi;
                    const size_t z0 = (size_t) tail_lo * kv->nb[1];
                    if (z0 < hi) ggml_backend_tensor_memset(kv, 0, z0, hi - z0);
                }
            }
        }
        for (int il = 0; il < L; ++il) tail_on[il] = !loc[il].empty();
        tail_dev = std::move(ndev);
        tail_parts = std::move(nparts);
        relayout();
        if (tctx) ggml_free(tctx);
        tctx = nctx;
        if (n != n_tail) {
            size_t n_split = tail_split.size();
            fprintf(stderr, "elastic: %d target layers in the cache past cell %d (bound %d, %zu matrices split, %.0f MiB copied)\n",
                    n, n ? lo : mem.n_ctx, bound, n_split, copied_bytes / 1048576.0);
        }
        n_tail = n;
        tail_bound = bound;
        tail_lo = lo;
        return tail_lo;
    }

    // the last forward's input to feat_layers[f] at token i (its row in the batch), n_embd floats
    void get_feat(float * dst, int f, int i) const {
        ggml_backend_tensor_get(feat, dst, ((size_t) f * n_max + i) * net.hp.n_embd * sizeof(float), net.hp.n_embd * sizeof(float));
    }

    // the last forward's hidden states (after output_norm) of its output rows
    void get_h(std::vector<float> & h, int nr) const {
        h.resize((size_t) nr * net.hp.n_embd);
        ggml_backend_tensor_get(xr, h.data(), 0, h.size() * sizeof(float));
    }

    void issue_copy(int k) {
        const int u = copied[k];
        for (const piece_t & p : units[u]) ggml_backend_tensor_set_async(copy, p.dev, p.host, 0, p.bytes);
        ggml_backend_event_record(ev_copied[slot_of[u]], copy);
    }

    // fill the slots with the first streamed units now, while the copy stream would otherwise idle (the
    // drafter's turn), so the next forward finds them there. Called from g_after_launch's helper thread while the
    // drafter computes; the streamer's own streams are idle: forward() ends with a synchronize and leaves no copy
    // pending (it issues at most C copies, the last ones consumed), and the thread is joined before the verify
    void prefetch() {
        if (prefetched > 0) return;
        const int K = (int) slots.size(), C = (int) copied.size();
        for (int k = 0; k < std::min(K, C); ++k) issue_copy(k);
        prefetched = std::min(K, C);
    }

    inputs_t views(ggml_context * c, const shape_t & sh) const {
        inputs_t in;
        in.pos      = ggml_view_1d(c, pos, 4 * sh.n, 0);
        in.kv_idx   = ggml_view_1d(c, kv_idx, sh.n, 0);
        in.mask     = ggml_view_2d(c, mask, sh.n_kv, sh.n, (size_t) sh.n_kv * sizeof(ggml_fp16_t), 0);
        in.tree     = ggml_view_2d(c, tree, 4, sh.n, 4 * sizeof(int32_t), 0);
        in.conv_idx = ggml_view_1d(c, conv_idx, 4 * sh.n, 0);
        in.rows     = ggml_view_1d(c, rows, sh.nr, 0);
        if (sh.n_out > 0) in.out_conv_idx = ggml_view_1d(c, out_conv_idx, 3 * sh.n_out, 0);
        return in;
    }

    // argmax over the vocabulary after each row
    std::vector<int32_t> forward(const batch_t & b) {
        const hparams_t & hp = net.hp;
        const llama_model & M = net.m();
        const shape_t sh = shape_of(b, mem);
        GGML_ASSERT(sh.n <= n_max && sh.n_src == 0 && !sh.to_pool && b.topk == 0);
        const int n = sh.n, nr = sh.nr;
        const double t0 = now_s();

        // inputs, and the embeddings looked up on the host
        {
            host_inputs_t h = host_inputs(b, sh);
            upload(pos, h.pos);
            upload(kv_idx, h.kv_idx);
            upload(mask, h.mask);
            upload(tree, h.tree);
            upload(conv_idx, h.conv_idx);
            upload(rows, h.rows);
            upload(out_conv_idx, h.out_conv_idx);
            if (net.noise) {
                std::vector<int64_t> np(nr);
                for (int r = 0; r < nr; ++r) np[r] = b.pos[b.rows[r]] + 1;
                upload(nidx, net.noise->slots(np));
            }
            const auto * tt = ggml_get_type_traits(M.tok_embd->type);
            std::vector<float> e((size_t) hp.n_embd * n);
            for (int i = 0; i < n; ++i) {
                tt->to_float((const char *) M.tok_embd->data + (size_t) b.tok[i] * M.tok_embd->nb[1], e.data() + (size_t) i * hp.n_embd, hp.n_embd);
            }
            upload(x[0], e);
        }

        const int U = (int) units.size(), K = (int) slots.size(), C = (int) copied.size();
        for (int k = prefetched; k < std::min(K, C); ++k) issue_copy(k);
        prefetched = 0;
        int k_next = 0;  // copied units computed so far
        for (int u = 0; u < U; ++u) {
            const int s = slot_of[u];
            ggml_context * c = arena_ctx(arena, 4096);
            ggml_cgraph * gf = ggml_new_graph_custom(c, 4096, false);
            inputs_t in = views(c, sh);
            if (u < hp.n_layer) {
                ggml_tensor * xi = ggml_view_2d(c, x[u % 2], hp.n_embd, n, hp.n_embd * sizeof(float), 0);
                for (size_t f = 0; f < feat_layers.size(); ++f) {
                    if (feat_layers[f] != u) continue;
                    ggml_build_forward_expand(gf, ggml_cpy(c, xi, ggml_view_2d(c, feat, hp.n_embd, n, hp.n_embd * sizeof(float),
                                                                               f * n_max * hp.n_embd * sizeof(float))));
                }
                ggml_tensor * xo = build_layer(c, gf, net, mem, u, xi, in, sh, &staged);
                if (u == hp.n_layer - 1) {
                    xo = ggml_get_rows(c, rms(c, xo, M.output_norm, hp.eps), in.rows);
                    ggml_build_forward_expand(gf, ggml_cpy(c, xo, ggml_view_2d(c, xr, hp.n_embd, nr, hp.n_embd * sizeof(float), 0)));
                } else {
                    ggml_build_forward_expand(gf, ggml_cpy(c, xo, ggml_view_2d(c, x[(u + 1) % 2], hp.n_embd, n, hp.n_embd * sizeof(float), 0)));
                }
            } else {
                const int j = u - hp.n_layer;
                ggml_tensor * w  = head[j];
                ggml_tensor * xv = ggml_view_2d(c, xr, hp.n_embd, nr, hp.n_embd * sizeof(float), 0);
                ggml_tensor * lg = ggml_mul_mat(c, w, xv);                                  // [rows_j, nr]
                if (head_base) {
                    // --residual-head: this chunk holds W - W_draft, so add the draft head's rows
                    ggml_tensor * hb = ggml_view_2d(c, head_base, head_base->ne[0], w->ne[1], head_base->nb[1],
                                                    (size_t) head_row0[j] * head_base->nb[1]);
                    lg = ggml_add(c, lg, ggml_mul_mat(c, hb, xv));
                }
                ggml_tensor * lgn = lg;
                if (net.noise) {
                    ggml_tensor * tab = net.noise->tab;
                    ggml_tensor * tj  = ggml_view_2d(c, tab, w->ne[1], tab->ne[1], tab->nb[1], (size_t) head_row0[j] * sizeof(float));
                    lgn = ggml_add(c, lg, ggml_get_rows(c, tj, ggml_view_1d(c, nidx, nr, 0)));
                }
                if (g_noise.cand()) {
                    const int K = g_noise.top_k;
                    GGML_ASSERT(cid && K <= cand_max && K <= w->ne[1]);
                    ggml_tensor * ti = ggml_top_k(c, lg, K);                                // [K, nr], any order
                    ggml_tensor * tv = ggml_get_rows(c, ggml_reshape_3d(c, lg, 1, w->ne[1], nr), ti);
                    const size_t off = (size_t) j * n_max * K;
                    ggml_build_forward_expand(gf, ggml_cpy(c, ti, ggml_view_2d(c, cid, K, nr, K * sizeof(int32_t), off * sizeof(int32_t))));
                    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_2d(c, tv, K, nr), ggml_view_2d(c, cval, K, nr, K * sizeof(float), off * sizeof(float))));
                } else {
                    ggml_tensor * a  = ggml_argmax(c, lgn);                                 // [nr]
                    ggml_tensor * mx = ggml_get_rows(c, ggml_reshape_3d(c, lgn, 1, w->ne[1], nr), ggml_reshape_2d(c, a, 1, nr));
                    ggml_build_forward_expand(gf, ggml_cpy(c, a, ggml_view_1d(c, am, nr, (size_t) j * n_max * sizeof(int32_t))));
                    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_reshape_1d(c, mx, nr), ggml_view_1d(c, val, nr, (size_t) j * n_max * sizeof(float))));
                }
                if (lgall) {
                    GGML_ASSERT(nr <= n_full);
                    const size_t V = ggml_nelements(lg0);
                    ggml_build_forward_expand(gf, ggml_cpy(c, lg, ggml_view_2d(c, lgall, lg->ne[0], nr, V * sizeof(float),
                                                                               (size_t) head_row0[j] * sizeof(float))));
                }
                if (want_gap) {
                    ggml_build_forward_expand(gf, ggml_cpy(c, ggml_view_1d(c, lg, lg->ne[0], 0),
                                                           ggml_view_1d(c, lg0, lg->ne[0], (size_t) head_row0[j] * sizeof(float))));
                }
            }
            if (!ggml_gallocr_alloc_graph(galloc, gf)) DIE("streamer: graph allocation failed");
            if (s >= 0) ggml_backend_event_wait(compute, ev_copied[s]);
            if (ggml_backend_graph_compute_async(compute, gf) != GGML_STATUS_SUCCESS) DIE("streamer: compute failed");
            if (s >= 0) {
                ggml_backend_event_record(ev_free[s], compute);
                if (k_next + K < C) {
                    ggml_backend_event_wait(copy, ev_free[s]);
                    issue_copy(k_next + K);
                }
                ++k_next;
            }
            ggml_free(c);
        }
        ggml_backend_synchronize(compute);

        const int n_chunks = (int) head.size();
        if (g_noise.cand()) {
            const int K = g_noise.top_k;
            std::vector<int32_t> ci((size_t) n_chunks * n_max * K);
            std::vector<float>   cv(ci.size());
            ggml_backend_tensor_get(cid,  ci.data(), 0, ci.size() * sizeof(int32_t));
            ggml_backend_tensor_get(cval, cv.data(), 0, cv.size() * sizeof(float));
            if (want_gap) {
                logits0.resize(ggml_nelements(lg0));
                ggml_backend_tensor_get(lg0, logits0.data(), 0, logits0.size() * sizeof(float));
                unpermute(logits0);
                gap = 0;
            }
            std::vector<int32_t> out(nr);
            std::vector<std::pair<float, int32_t>> cc;
            for (int r = 0; r < nr; ++r) {
                cc.clear();
                for (int j = 0; j < n_chunks; ++j) {
                    for (int k = 0; k < K; ++k) {
                        const size_t i = ((size_t) j * n_max + r) * K + k;
                        cc.push_back({cv[i], tok_of_row(ci[i] + head_row0[j])});
                    }
                }
                keep_set(cc, K, g_noise.top_p, g_noise.T);
                out[r] = sample_kept(cc, b.pos[b.rows[r]] + 1);
                if (g_kept_on) {
                    if (r == 0) kept_rows.assign(nr, {});
                    for (const auto & [l, t] : cc) kept_rows[r].push_back({l, t, g_noise.at(b.pos[b.rows[r]] + 1, t)});
                }
            }
            tm.compute += now_s() - t0;
            tm.calls++;
            return out;
        }
        std::vector<int32_t> a((size_t) n_chunks * n_max);
        std::vector<float>   v((size_t) n_chunks * n_max);
        ggml_backend_tensor_get(am, a.data(), 0, a.size() * sizeof(int32_t));
        ggml_backend_tensor_get(val, v.data(), 0, v.size() * sizeof(float));
        if (want_gap) {
            logits0.resize(ggml_nelements(lg0));
            ggml_backend_tensor_get(lg0, logits0.data(), 0, logits0.size() * sizeof(float));
            unpermute(logits0);
            std::vector<float> l = logits0;
            std::partial_sort(l.begin(), l.begin() + 2, l.end(), std::greater<float>());
            gap = l[0] - l[1];
        }
        std::vector<int32_t> out(nr);
        for (int r = 0; r < nr; ++r) {
            int best = 0;
            for (int j = 1; j < n_chunks; ++j) if (v[(size_t) j * n_max + r] > v[(size_t) best * n_max + r]) best = j;
            out[r] = tok_of_row(a[(size_t) best * n_max + r] + head_row0[best]);
        }
        tm.compute += now_s() - t0;
        tm.calls++;
        return out;
    }
};

// ---------------------------------------------------------------------------------------------
// batches

// rows of [3 conv rows | n tokens] for a token, given the row of its parent (or -1 at the start)
static void conv_window(std::vector<int32_t> & idx, const std::vector<int> & parent, int t, int R) {
    // three predecessors along the path, oldest first; before the first token, the conv rows
    int w[4];
    w[3] = R + t;
    int cur = t;
    int before = 0;  // how many steps back past the first token we are
    for (int j = 2; j >= 0; --j) {
        if (before == 0 && parent[cur] >= 0) {
            cur  = parent[cur];
            w[j] = R + cur;
        } else {
            ++before;
            w[j] = R - before;  // R - 1 is the newest conv row
        }
    }
    idx.insert(idx.end(), w, w + 4);
}

// a forward over tokens that form a tree (parents index earlier tokens, -1 = after the committed
// state), in depth-first order; `out` is the token whose state is committed (-1: none)
static batch_t tree_batch(const std::vector<int32_t> & tok, const std::vector<int> & parent, int prefix_len, int out) {
    const int n = (int) tok.size();
    batch_t b;
    b.tok = tok;
    b.pos.resize(n);
    b.kv_start = prefix_len;
    b.n_kv     = prefix_len + n;
    b.prefix   = prefix_len;
    b.visible.resize(n);
    std::vector<int> depth(n), n_children(n, 0), last_child(n, -1);
    for (int t = 0; t < n; ++t) {
        const int p = parent[t];
        GGML_ASSERT(p < t);
        depth[t]  = p < 0 ? 0 : depth[p] + 1;
        b.pos[t]  = prefix_len + depth[t];
        if (p >= 0) { n_children[p]++; last_child[p] = t; b.visible[t] = b.visible[p]; }
        b.visible[t].push_back(prefix_len + t);
    }
    // stack slots: a node with several children keeps its state until its last child loads it
    b.tree.assign(4 * n, -1);
    std::vector<int> slot_of(n, -1), free_slots;
    for (int t = 0; t < n; ++t) {
        const int p = parent[t];
        if (p < 0) {
            GGML_ASSERT(t == 0);
            b.tree[4 * t + 0] = 0;
        } else if (p != t - 1) {
            GGML_ASSERT(slot_of[p] >= 0);
            b.tree[4 * t + 1] = slot_of[p];
        }
        if (p >= 0 && slot_of[p] >= 0 && last_child[p] == t) {
            free_slots.push_back(slot_of[p]);
            slot_of[p] = -1;
        }
        if (n_children[t] > 1) {
            if (free_slots.empty()) free_slots.push_back(b.n_stack++);
            slot_of[t] = free_slots.back();
            free_slots.pop_back();
            b.tree[4 * t + 2] = slot_of[t];
        }
        conv_window(b.conv_idx, parent, t, 3);
    }
    b.n_stack = std::max(b.n_stack, 1);
    if (out >= 0) {
        b.tree[4 * out + 3] = 0;
        b.out_conv_idx.assign(b.conv_idx.begin() + 4 * out + 1, b.conv_idx.begin() + 4 * out + 4);
    }
    return b;
}

// depth-first order of a tree given in creation order (parents before children); returns order
// (new -> old) and the parents in the new numbering
static void dfs_order(const std::vector<int> & parent, std::vector<int> & order, std::vector<int> & new_parent) {
    const int n = (int) parent.size();
    std::vector<std::vector<int>> children(n);
    std::vector<int> roots;
    for (int i = 0; i < n; ++i) (parent[i] < 0 ? roots : children[parent[i]]).push_back(i);
    order.clear();
    std::vector<int> st(roots.rbegin(), roots.rend());
    while (!st.empty()) {
        const int i = st.back();
        st.pop_back();
        order.push_back(i);
        for (auto it = children[i].rbegin(); it != children[i].rend(); ++it) st.push_back(*it);
    }
    std::vector<int> old_to_new(n);
    for (int k = 0; k < n; ++k) old_to_new[order[k]] = k;
    new_parent.resize(n);
    for (int k = 0; k < n; ++k) new_parent[k] = parent[order[k]] < 0 ? -1 : old_to_new[parent[order[k]]];
}

// ---------------------------------------------------------------------------------------------
// target

struct target_t {
    net_t &      net;
    memory_t &   mem;
    streamer_t * streamer = nullptr;
    timing_t     tm;
    graph_cache_t arena;
    // --accept-ratio: the last verify's full logits, and each tree node's row in them
    std::vector<float> full;
    std::vector<std::vector<kept_t>> kept_node;   // SPX_RELAX_DUMP: each verified node's kept set
    std::vector<int>   full_row;

    std::vector<int32_t> run(const batch_t & b) {
        return streamer ? streamer->forward(b) : forward(net, mem, b, arena, &tm).argmax;
    }

    // runs tokens as a chain from the committed state at prefix_len and commits all of them;
    // returns the argmax after the last one
    // h (--mtp, streamed only): every token's hidden state, appended
    // chunks end at multiples of chunk in absolute position, so a prefill resumed from a chunk boundary
    // runs the same batches as one from 0 (and gives the same state). on_chunk (if set) sees the
    // position each chunk ends at
    int32_t prefill(const std::vector<int32_t> & tokens, int prefix_len, int chunk, std::vector<float> * h = nullptr,
                    const std::function<void(int)> & on_chunk = nullptr) {
        int32_t next = -1;
        for (int i0 = 0, n = 0; i0 < (int) tokens.size(); i0 += n) {
            n = std::min(chunk - (prefix_len + i0) % chunk, (int) tokens.size() - i0);
            std::vector<int32_t> tok(tokens.begin() + i0, tokens.begin() + i0 + n);
            std::vector<int> parent(n);
            for (int i = 0; i < n; ++i) parent[i] = i - 1;
            batch_t b = tree_batch(tok, parent, prefix_len + i0, n - 1);
            b.rows = {n - 1};
            if (h) {
                GGML_ASSERT(streamer);
                b.rows.resize(n);
                for (int i = 0; i < n; ++i) b.rows[i] = i;
            }
            next = run(b).back();
            if (h) {
                std::vector<float> hc;
                streamer->get_h(hc, n);
                h->insert(h->end(), hc.begin(), hc.end());
            }
            if (on_chunk) on_chunk(prefix_len + i0 + n);
        }
        return next;
    }

    // runs chain + tree (creation order, chain first) and commits the chain; returns the greedy
    // token after every node, in the given order
    // h (--mtp, streamed only): per token in the given order, its hidden state (the chain's
    // root and the tree; earlier chain tokens are left zero)
    // row_of (if set): per token in the given order, its row in the forward's batch
    std::vector<int32_t> verify(const std::vector<int32_t> & tokens, const std::vector<int> & parents, int prefix_len, int chain_len,
                                std::vector<float> * h = nullptr, std::vector<int> * row_of = nullptr) {
        std::vector<int> order, par;
        dfs_order(parents, order, par);
        if (row_of) {
            row_of->assign(tokens.size(), -1);
            for (size_t k = 0; k < order.size(); ++k) (*row_of)[order[k]] = (int) k;
        }
        for (int i = 0; i < chain_len; ++i) GGML_ASSERT(order[i] == i);  // the chain stays first
        std::vector<int32_t> tok(order.size());
        for (size_t k = 0; k < order.size(); ++k) tok[k] = tokens[order[k]];
        batch_t b = tree_batch(tok, par, prefix_len, chain_len - 1);
        for (int k = chain_len - 1; k < (int) tok.size(); ++k) b.rows.push_back(k);
        std::vector<int32_t> am = run(b);
        std::vector<int32_t> greedy(tokens.size(), -1);
        for (int k = chain_len - 1; k < (int) tok.size(); ++k) greedy[order[k]] = am[k - (chain_len - 1)];
        if (g_kept_on && streamer && !streamer->kept_rows.empty()) {
            kept_node.assign(tokens.size(), {});
            for (int k = chain_len - 1; k < (int) tok.size(); ++k) kept_node[order[k]] = std::move(streamer->kept_rows[k - (chain_len - 1)]);
            streamer->kept_rows.clear();
        }
        if (streamer && streamer->lgall) {
            streamer->get_full(full, tok.size() - (chain_len - 1));
            full_row.assign(tokens.size(), -1);
            for (int k = chain_len - 1; k < (int) tok.size(); ++k) full_row[order[k]] = k - (chain_len - 1);
        }
        if (h) {
            GGML_ASSERT(streamer);
            const int E = net.hp.n_embd, nr = (int) tok.size() - (chain_len - 1);
            std::vector<float> hr;
            streamer->get_h(hr, nr);
            h->assign(tokens.size() * E, 0.0f);
            for (int k = chain_len - 1; k < (int) tok.size(); ++k) {
                std::copy_n(hr.begin() + (size_t) (k - (chain_len - 1)) * E, E, h->begin() + (size_t) order[k] * E);
            }
        }
        return greedy;
    }
};

// ---------------------------------------------------------------------------------------------
// draft

struct dnode_t {
    int32_t token;
    int     parent;
    float   nll;
    int     pos;
    int     slot    = -1;     // pool slot of the state after this token, once expanded
    int32_t top1    = -1;     // the draft's most likely next token, once expanded
    int     kv      = -1;     // its K/V cell
    bool    evicted = false;  // expanded but its state is gone: no more children
    // --mtp
    int32_t guess     = -1;   // the MTP block's guess for this node's most likely child
    int     mtp_cell  = -1;   // the MTP cell of this node's own pair (its parent's row, this token)
    int32_t mtp_tok[4]   = {-1, -1, -1, -1};  // once expanded: the tokens its MTP rows were given
    int32_t mtp_guess[4] = {-1, -1, -1, -1};  // and each row's guess for the child after that token
    int32_t guess2    = -1;   // --mtp-len 2: the guess for the child after `guess`
    int32_t mtp_guess2 = -1;  // once expanded: its MTP rows' second guess
    float   top1_lp = 0;      // once expanded: the log-probability of top1
    std::vector<int32_t> dist_ids;  // --dist-dump: once expanded, its top-k and unsharpened log-probs
    std::vector<float>   dist_lp;
    std::vector<float>   dist_h;
    bool no_slot = false;           // expanded with no pool slot left, so its children were never candidates
    std::vector<kept_t> dkept;      // SPX_RELAX_DUMP: once expanded, the draft's kept set
};

struct cand_t {
    float nll; int parent; int32_t token;
    bool operator>(const cand_t & o) const {
        return nll != o.nll ? nll > o.nll : (parent != o.parent ? parent > o.parent : token > o.token);
    }
};

struct drafter_t {
    net_t &    net;
    memory_t & mem;
    int budget, depth, width, topk;
    double min_gain = 0.0;
    long n_early_stops = 0;
    long n_orphan_pops = 0;   // popped candidates left as leaves because the pool evicted their parent's state
    // --tree-survey: why the last tree ended (0 depth, 1 min_gain, 2 no expandable candidate under the
    // budget threshold, 3 candidates ran out), and per output node its reach NLL and top-1 log-prob
    int end_reason = 0;
    std::vector<float> out_nll, out_top1_lp;
    std::vector<int> out_id;   // --dist-dump: per output node, its index in nodes
    std::unordered_set<int32_t> eos;
    timing_t tm;
    std::map<int, graph_cache_t> arena_chain;   // per padded chain length
    graph_cache_t arena_level;
    std::vector<uint8_t> arena_commit;

    // --mtp: each expanded node's MTP row guesses the child of its top-1 child; when that child is
    // expanded, the guess runs right after it in the same forward (continuing its state), so one
    // forward expands two levels when the guess is in the child's top-k. The guess only picks
    // which token to try: its probability is the draft's own, from the child's row
    bool mtp = false;
    int mtp_k = 1;                // MTP rows per expanded node: its mtp_k most likely children
    int mtp_len = 1;              // guesses per chain: 2 also runs the guess's own guess as a row
    int rows = 0;                 // rows per level forward (0: one per popped node and per guess)
    std::vector<float> chain_h;   // per chain token, the target's hidden state at the position before it
    long n_guess = 0, n_guess_hit = 0, n_guess_top1 = 0, n_level_fwd = 0, n_level_nodes = 0;
    long n_draft_fwd = 0;         // every draft forward (chain and level), never reset: callers take differences
    long n_guess2 = 0, n_guess2_hit = 0, n_guess2_top1 = 0;

    // --extra: leaves added to the verify only, no draft forward: nodes past the budget, heap candidates
    // and, under unexpanded leaves, the MTP guess chain at extra_mtp_nll per guess (< 0: no guesses)
    int extra = 0;
    int extra_rows = 0;                       // and at most this many verify rows in all (0: no cap)
    float extra_mtp_nll = 0.5f;
    bool extra_heap = true;
    // the extras' rows shrink linearly from all at extra_ctx_full context tokens to none at extra_ctx_off
    // (0: no taper): each verified row attends over the whole context, which costs more past ~16k
    int extra_ctx_full = 0, extra_ctx_off = 0;
    // --resident-extra-rows: the cap with target layers in VRAM. Verification is PCIe-bound while the target
    // streams, so extras are nearly free; each resident layer removes a copy but not its compute, and by
    // ~8 layers a 128-row verify is compute-bound. The cap moves linearly from extra_rows at no resident
    // layers to extra_rows_res at res_full of them (n_res is set every step; 0: off)
    int extra_rows_res = 0, n_res = 0, res_full = 8;
    int n_out_base = 0;                       // output nodes before the extras
    long n_extra = 0, n_extra_mtp = 0, n_rows = 0;
    // --spec-probe: (node, token) candidates for the reached node left after the extras, best first,
    // and how often the reached pair ranked below 1, 2, 4, 8, 16, 64 of them
    bool spec_probe = false;
    std::vector<std::pair<int, int32_t>> spec;
    std::vector<float> spec_nll;
    std::vector<int8_t> spec_kind;            // 0: tree node past the budget, 1: heap candidate, 2: MTP guess
    int spec_cap = 64;
    long n_spec_steps = 0, n_spec_hit[6] = {};

    std::vector<dnode_t> nodes;
    std::vector<cand_t>  heap;   // min-heap on nll via std::greater
    std::vector<int>     free_slots;
    std::vector<int>     tree_nodes;
    float threshold = INFINITY;
    int prefix_len = 0, root = 0;

    int rows_per_level() const { return rows > 0 ? rows : mtp ? (1 + mtp_len) * width : width; }
    // per draft KV cell, mtp_k first-step cells, then (--mtp-len 2) one second-step cell
    int mtp_stride() const { return mtp_k + (mtp_len > 1 ? 1 : 0); }
    int mtp_cell(int kv, int j) const { const int C = prefix_len + root + 1; return C + mtp_stride() * (kv - C + 1) + j; }

    void heap_push(const cand_t & cnd) { heap.push_back(cnd); std::push_heap(heap.begin(), heap.end(), std::greater<>()); }
    cand_t heap_pop() { std::pop_heap(heap.begin(), heap.end(), std::greater<>()); cand_t x = heap.back(); heap.pop_back(); return x; }

    dnode_t make_node(int32_t token, int parent, float nll) const {
        dnode_t nd{token, parent, nll, nodes[parent].pos + 1};
        for (int j = 0; j < mtp_k; ++j) {
            if (nodes[parent].mtp_tok[j] == token) {
                nd.guess = nodes[parent].mtp_guess[j];
                nd.mtp_cell = mtp_cell(nodes[parent].kv, j);
                if (j == 0) nd.guess2 = nodes[parent].mtp_guess2;
            }
        }
        return nd;
    }

    int add_node(int32_t token, int parent, float nll) {
        nodes.push_back(make_node(token, parent, nll));
        const int id = (int) nodes.size() - 1;
        tree_nodes.push_back(id);
        if ((int) tree_nodes.size() >= budget) {
            std::vector<float> nl;
            for (int i : tree_nodes) nl.push_back(nodes[i].nll);
            std::nth_element(nl.begin(), nl.begin() + budget - 1, nl.end());
            threshold = nl[budget - 1];
        }
        return id;
    }

    // one row's results: the node's top-1 (and MTP fields), and its children as candidates unless
    // its state is gone (parent_nll infinite); `skip` is a child already made a node
    void push_row(const result_t & r, int row, int node, float parent_nll, int32_t skip = -1) {
        const float * lp = r.top_lp.data() + (size_t) row * topk;
        const int32_t * ids = r.top_ids.data() + (size_t) row * topk;
        const int top_j = (int) (std::max_element(lp, lp + topk) - lp);
        nodes[node].top1 = ids[top_j];
        nodes[node].top1_lp = lp[top_j];
        if (g_relax && row < (int) r.dkept.size()) nodes[node].dkept = r.dkept[row];
        if (g_dist) {
            nodes[node].dist_ids.assign(ids, ids + topk);
            nodes[node].dist_lp.assign(r.raw_lp.begin() + (size_t) row * topk, r.raw_lp.begin() + (size_t) (row + 1) * topk);
            const size_t He = net.hp.n_embd;
            nodes[node].dist_h.assign(r.h.begin() + row * He, r.h.begin() + (row + 1) * He);
        }
        for (int j = 0; j < (int) r.mtp_tok.size() / (int) (r.top_lp.size() / topk); ++j) {
            nodes[node].mtp_tok[j]   = r.mtp_tok[(size_t) row * mtp_k + j];
            nodes[node].mtp_guess[j] = r.mtp_guess[(size_t) row * mtp_k + j];
        }
        if (!r.mtp_guess2.empty()) nodes[node].mtp_guess2 = r.mtp_guess2[row];
        if (!std::isfinite(parent_nll)) return;
        for (int j = 0; j < topk; ++j) {
            if (!std::isfinite(lp[j]) || ids[j] == skip) continue;
            heap_push({parent_nll - lp[j], node, ids[j]});
        }
    }

    void trim_heap() {
        if ((int) heap.size() > budget) {
            std::sort(heap.begin(), heap.end(), [](const cand_t & a, const cand_t & b) { return b > a; });
            heap.resize(budget);
            std::make_heap(heap.begin(), heap.end(), std::greater<>());
        }
    }

    // the MTP cells the rows after node x see beyond the committed ones: the pair of every node on
    // its path below the root that has one (its parent's MTP rows were given it)
    std::vector<int> mtp_path(int x) const {
        std::vector<int> v;
        for (int y = x; y > root; y = nodes[y].parent) if (nodes[y].mtp_cell >= 0) v.push_back(nodes[y].mtp_cell);
        return v;
    }

    // the MTP fields of a forward whose rows 0..n-1 are at KV cells kv0.. and follow nodes path_of[k]
    // (-1: a dummy row, seeing only itself)
    void mtp_fields(batch_t & b, int kv0, const std::vector<int> & path_of) const {
        const int n = (int) path_of.size();
        b.mtp_k = mtp_k;
        b.mtp_prefix = prefix_len + root + 1;
        b.mtp_cell.resize((size_t) n * mtp_k);
        b.mtp_visible.assign((size_t) n * mtp_k, {});
        for (int k = 0; k < n; ++k) {
            const std::vector<int> v = path_of[k] >= 0 ? mtp_path(path_of[k]) : std::vector<int>();
            for (int j = 0; j < mtp_k; ++j) {
                const int cell = mtp_cell(kv0 + k, j);
                b.mtp_cell[k * mtp_k + j] = cell;
                b.mtp_visible[k * mtp_k + j] = v;
                b.mtp_visible[k * mtp_k + j].push_back(cell);
            }
        }
        if (mtp_len > 1) {
            // the second step sees what the first did, plus the first step's pair
            b.mtp_cell2.resize(n);
            b.mtp_visible2.assign(n, {});
            for (int k = 0; k < n; ++k) {
                b.mtp_cell2[k] = mtp_cell(kv0 + k, mtp_k);
                b.mtp_visible2[k] = b.mtp_visible[k];
                b.mtp_visible2[k].push_back(b.mtp_cell2[k]);
            }
        }
    }

    // MTP cells at positions pos0.. for the pairs (h[i], tok[i]): the committed context
    void mtp_commit(const std::vector<float> & h, const std::vector<int32_t> & tok, int pos0) {
        const int E = net.hp.n_embd, N = (int) tok.size();
        GGML_ASSERT((int) h.size() == N * E);
        for (int i0 = 0, n = 0; i0 < N; i0 += n) {
            n = std::min(512 - (pos0 + i0) % 512, N - i0);   // aligned like target_t::prefill
            ggml_context * c = arena_ctx(arena_commit, GRAPH_MAX);
            ggml_cgraph * gf = ggml_new_graph_custom(c, GRAPH_MAX, false);
            ggml_tensor * ht = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, n);
            ggml_tensor * tt = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
            ggml_set_input(ht);
            ggml_set_input(tt);
            std::vector<int> pos(n);
            std::vector<int32_t> cell(n);
            std::vector<std::vector<int>> vis(n);
            for (int i = 0; i < n; ++i) {
                pos[i] = cell[i] = pos0 + i0 + i;
                for (int j = 0; j <= i; ++j) vis[i].push_back(pos0 + i0 + j);
            }
            mtp_inputs_t mi = mtp_inputs(c, mem, pos, cell, pos0 + i0, vis);
            mtp_block(c, gf, net, mem, ht, tt, mi.in, mi.sh);   // only its K/V writes are in the graph
            if (net.sched_graph) { ggml_backend_sched_reset(net.sched); net.sched_graph = nullptr; }
            if (!ggml_backend_sched_alloc_graph(net.sched, gf)) DIE("MTP commit: graph allocation failed");
            ggml_backend_tensor_set(ht, h.data() + (size_t) i0 * E, 0, ggml_nbytes(ht));
            ggml_backend_tensor_set(tt, tok.data() + i0, 0, ggml_nbytes(tt));
            mtp_upload(mi);
            if (ggml_backend_sched_graph_compute(net.sched, gf) != GGML_STATUS_SUCCESS) DIE("MTP commit failed");
            ggml_backend_sched_reset(net.sched);
            ggml_free(c);
        }
    }

    // tokens/parents over what the target verifies: the chain (nodes 0..m-1, the root is m-1),
    // then tree nodes in creation order
    void build(int prefix, const std::vector<int32_t> & chain, std::vector<int32_t> & out_tok, std::vector<int> & out_par,
               std::vector<int32_t> & out_top1) {
        prefix_len = prefix;
        nodes.clear();
        heap.clear();
        free_slots.clear();
        tree_nodes.clear();
        threshold = INFINITY;
        for (int s = mem.n_pool - 3; s >= 0; --s) free_slots.push_back(s);  // the last two are scratch (see expand)
        const int m = (int) chain.size();
        for (int i = 0; i < m; ++i) nodes.push_back({chain[i], i - 1, 0.0f, prefix + i});
        root = m - 1;
        nodes[root].slot = free_slots.back();
        free_slots.pop_back();
        NVTX_PUSH("mtp_commit");
        if (mtp) mtp_commit(chain_h, chain, prefix);
        NVTX_POP();

        {
            // padded with dummy tokens after the root to 8, 16, 32, ... rows, each size in its own
            // arena: the chain's length changes every step, and a fixed shape keeps the forward's
            // CUDA graph instead of launching ~2000 kernels one by one. The dummies only extend the
            // chain past the root (whose state is the one kept), into KV cells the levels overwrite
            int npad = 8;
            while (npad < m) npad *= 2;
            std::vector<int32_t> ctok(chain.begin(), chain.end());
            ctok.resize(npad, 0);
            std::vector<int> parent(npad);
            for (int i = 0; i < npad; ++i) parent[i] = i - 1;
            batch_t b = tree_batch(ctok, parent, prefix, root);
            b.to_pool   = true;
            b.out_slots = {nodes[root].slot};
            b.rows      = {root};
            b.topk      = topk;
            for (int i = 0; i < m; ++i) nodes[i].kv = prefix + i;
            if (mtp) mtp_fields(b, nodes[root].kv, {root});
            NVTX_PUSH("chain");
            result_t r = forward(net, mem, b, arena_chain[npad], &tm);
            NVTX_POP();
            n_draft_fwd++;
            push_row(r, 0, root, 0.0f);
            trim_heap();
        }
        int kv_len = prefix + m;

        end_reason = 0;
        for (int level = 0; level < depth - 1; ++level) {
            // `width` nodes, each with its guess's row when it has one (filling spare rows with more
            // nodes instead was slower: they are low-reach siblings, like a wider level)
            std::vector<int> batch;
            int rows = 0;
            while (!heap.empty() && (int) batch.size() < width) {
                const cand_t cnd = heap_pop();
                if (cnd.nll >= threshold) continue;
                const int id = add_node(cnd.token, cnd.parent, cnd.nll);
                if (!eos.count(cnd.token) && nodes[cnd.parent].evicted) n_orphan_pops++;
                if (!eos.count(cnd.token) && !nodes[cnd.parent].evicted) {
                    batch.push_back(id);
                    rows += 1 + (mtp && nodes[id].guess >= 0 && !eos.count(nodes[id].guess));
                }
            }
            if (batch.empty()) { end_reason = 2; break; }
            // the batch's summed reach probability is the number of tokens it is expected to add to
            // the accepted path (if the draft is calibrated); below min_gain a level costs more
            // than it returns, and the popped nodes stay in the tree as leaves
            double gain = 0;
            for (int i : batch) gain += exp(-nodes[i].nll);
            if (gain < min_gain) { n_early_stops++; end_reason = 1; break; }
            expand(batch, kv_len);
            kv_len += rows_per_level();
            evict();
            if (heap.empty()) { end_reason = 3; break; }
        }

        // the budget most likely tree nodes, closed under parents
        std::vector<int> by_nll = tree_nodes;
        std::stable_sort(by_nll.begin(), by_nll.end(), [&](int a, int b) { return nodes[a].nll < nodes[b].nll; });
        if ((int) by_nll.size() > budget) by_nll.resize(budget);
        std::unordered_set<int> keep(by_nll.begin(), by_nll.end());
        std::unordered_map<int, int> index;
        for (int i = 0; i < m; ++i) index[i] = i;
        out_tok.assign(chain.begin(), chain.end());
        out_par.clear();
        for (int i = 0; i < m; ++i) out_par.push_back(i - 1);
        out_top1.assign(m, -1);
        out_top1[root] = nodes[root].top1;
        out_nll.assign(m, 0.0f);
        out_top1_lp.assign(m, 0.0f);
        out_top1_lp[root] = nodes[root].top1_lp;
        out_id.resize(m);
        for (int i = 0; i < m; ++i) out_id[i] = i;
        for (int i : tree_nodes) {
            if (keep.count(i) && index.count(nodes[i].parent)) {
                index[i] = (int) out_tok.size();
                out_tok.push_back(nodes[i].token);
                out_par.push_back(index[nodes[i].parent]);
                out_top1.push_back(nodes[i].top1);
                out_nll.push_back(nodes[i].nll);
                out_top1_lp.push_back(nodes[i].top1_lp);
                out_id.push_back(i);
            }
        }
        n_out_base = (int) out_tok.size();
        n_rows += n_out_base;
        spec.clear();
        spec_nll.clear();
        spec_kind.clear();
        if (extra <= 0 && !spec_probe) return;

        // node < 0: a heap candidate, made a node when taken
        struct ext_t {
            float nll; int parent; int32_t token; int node;
            bool operator>(const ext_t & o) const { return nll > o.nll; }
        };
        std::priority_queue<ext_t, std::vector<ext_t>, std::greater<>> q;
        auto push_guess = [&](int i, int32_t g) {
            if (extra_mtp_nll >= 0 && g >= 0 && nodes[i].top1 < 0 && !eos.count(nodes[i].token)) {
                q.push({nodes[i].nll + extra_mtp_nll, i, g, -2});
            }
        };
        if (extra_heap) {
            for (int i : tree_nodes) if (!index.count(i)) q.push({nodes[i].nll, nodes[i].parent, nodes[i].token, i});
            for (const cand_t & c : heap) q.push({c.nll, c.parent, c.token, -1});
        }
        for (int k = m; k < n_out_base; ++k) push_guess(out_id[k], nodes[out_id[k]].guess);
        std::set<std::pair<int, int32_t>> taken;   // (parent node, token) of every output node
        for (int k = root + 1; k < n_out_base; ++k) taken.insert({nodes[out_id[k]].parent, out_tok[k]});
        double f = 1.0;
        if (extra_ctx_off > extra_ctx_full && prefix_len > extra_ctx_full) {
            f = std::max(0.0, (double) (extra_ctx_off - prefix_len) / (extra_ctx_off - extra_ctx_full));
        }
        const int max_add = (int) (extra * f);
        int cap = extra_rows;
        if (extra_rows > 0 && extra_rows_res > 0) {
            cap = extra_rows + (int) std::lround((extra_rows_res - extra_rows) * std::min(1.0, (double) n_res / res_full));
        }
        const int max_rows = cap > 0 ? n_out_base + (int) (std::max(0, cap - n_out_base) * f) : std::numeric_limits<int>::max();
        int added = 0;
        while (!q.empty() && added < max_add && (int) out_tok.size() < max_rows) {
            const ext_t e = q.top();
            q.pop();
            if (!index.count(e.parent) || !taken.insert({e.parent, e.token}).second) continue;
            int i = e.node;
            if (i < 0) {
                const bool mtp_guess = i == -2;
                nodes.push_back(make_node(e.token, e.parent, e.nll));
                i = (int) nodes.size() - 1;
                if (mtp_guess) {
                    n_extra_mtp++;
                    // the guess after a guess is its parent's guess2
                    if (nodes[e.parent].guess == e.token) nodes[i].guess = nodes[e.parent].guess2;
                }
            }
            index[i] = (int) out_tok.size();
            out_tok.push_back(e.token);
            out_par.push_back(index[e.parent]);
            out_top1.push_back(nodes[i].top1);
            out_nll.push_back(e.nll);
            out_top1_lp.push_back(nodes[i].top1_lp);
            out_id.push_back(i);
            push_guess(i, nodes[i].guess);
            added++;
        }
        n_extra += added;
        n_rows += added;
        while (spec_probe && !q.empty() && (int) spec.size() < spec_cap) {
            const ext_t e = q.top();
            q.pop();
            if (index.count(e.parent) && taken.insert({e.parent, e.token}).second) {
                spec.push_back({e.parent, e.token});
                spec_nll.push_back(e.nll);
                spec_kind.push_back(e.node >= 0 ? 0 : e.node == -1 ? 1 : 2);
            }
        }
    }

    // every level runs rows_per_level() rows, padded with dummies that use their own KV cell and
    // scratch pool slots: one graph shape for all levels, so CUDA graphs are reused. Dummies read
    // scratch_in, which is never written (zero), and write scratch_out, which is never read: a single
    // slot read and written by every dummy of every level carried a state iterated without end,
    // which under a q5_1 pool's requantization grew past fp16 range, and the NaN rows' argmax then
    // fed the MTP block's embedding lookup an invalid token
    void expand(const std::vector<int> & batch, int kv_len) {
        const int n = rows_per_level();
        const int scratch_in = mem.n_pool - 1, scratch_out = mem.n_pool - 2;
        batch_t b;
        b.to_pool   = true;
        b.kv_start  = kv_len;
        b.n_kv      = kv_len + n;
        b.prefix    = prefix_len;
        b.n_stack   = 1;
        b.visible.resize(n);
        b.tree.assign(4 * n, -1);
        const int R = 3 * n;  // rows of the gathered parents' conv states
        struct item_t { int node, row, grow = -1; int32_t gtok = -1; int gslot = -1; int grow2 = -1; int32_t gtok2 = -1; int gslot2 = -1; };
        std::vector<item_t> items;
        int r = 0;
        for (int id : batch) {
            item_t it{id, r};
            {
                dnode_t & nd = nodes[id];
                const int ps = nodes[nd.parent].slot;
                GGML_ASSERT(ps >= 0);
                nd.kv = kv_len + r;
                b.tok.push_back(nd.token);
                b.pos.push_back(nd.pos);
                for (int j = id; j >= 0; j = nodes[j].parent) b.visible[r].push_back(nodes[j].kv);
                b.src_slots.push_back(ps);
                b.tree[4 * r + 0] = ps;
                const int32_t w[4] = {3 * r, 3 * r + 1, 3 * r + 2, R + r};
                b.conv_idx.insert(b.conv_idx.end(), w, w + 4);
                if (!eos.count(nd.token) && !free_slots.empty()) {
                    nd.slot = free_slots.back();
                    free_slots.pop_back();
                    b.tree[4 * r + 3] = nd.slot;
                    b.out_slots.push_back(nd.slot);
                    b.out_conv_idx.insert(b.out_conv_idx.end(), w + 1, w + 4);
                }
                b.rows.push_back(r);
            }
            ++r;
            const dnode_t & nd = nodes[id];
            const int later = (int) batch.size() - (int) items.size() - 1;   // popped nodes still to place
            if (mtp && nd.guess >= 0 && nd.slot >= 0 && !eos.count(nd.guess) && !free_slots.empty() && r + 1 + later <= n) {
                // the guessed child, continuing the state the row before leaves (tree[0..1] < 0)
                it.grow  = r;
                it.gtok  = nd.guess;
                it.gslot = free_slots.back();
                free_slots.pop_back();
                b.tok.push_back(nd.guess);
                b.pos.push_back(nd.pos + 1);
                b.visible[r] = b.visible[r - 1];
                b.visible[r].push_back(kv_len + r);
                b.src_slots.push_back(scratch_in);
                const int32_t w[4] = {3 * (r - 1) + 1, 3 * (r - 1) + 2, R + r - 1, R + r};
                b.conv_idx.insert(b.conv_idx.end(), w, w + 4);
                b.tree[4 * r + 3] = it.gslot;
                b.out_slots.push_back(it.gslot);
                b.out_conv_idx.insert(b.out_conv_idx.end(), w + 1, w + 4);
                b.rows.push_back(r);
                ++r;
                n_guess++;
                if (mtp_len > 1 && nd.guess2 >= 0 && !eos.count(nd.guess2) && !free_slots.empty() && r + 1 + later <= n) {
                    // the guess's own guess, continuing the guessed row's state
                    it.grow2  = r;
                    it.gtok2  = nd.guess2;
                    it.gslot2 = free_slots.back();
                    free_slots.pop_back();
                    b.tok.push_back(nd.guess2);
                    b.pos.push_back(nd.pos + 2);
                    b.visible[r] = b.visible[r - 1];
                    b.visible[r].push_back(kv_len + r);
                    b.src_slots.push_back(scratch_in);
                    const int32_t w2[4] = {w[1], w[2], w[3], R + r};
                    b.conv_idx.insert(b.conv_idx.end(), w2, w2 + 4);
                    b.tree[4 * r + 3] = it.gslot2;
                    b.out_slots.push_back(it.gslot2);
                    b.out_conv_idx.insert(b.out_conv_idx.end(), w2 + 1, w2 + 4);
                    b.rows.push_back(r);
                    ++r;
                    n_guess2++;
                }
            }
            items.push_back(it);
        }
        b.n_dummy = n - r;
        g_n_dummy += b.n_dummy;
        g_n_level++;
        for (; r < n; ++r) {
            b.tok.push_back(0);
            b.pos.push_back(0);
            b.visible[r] = {kv_len + r};
            b.src_slots.push_back(scratch_in);
            // GatedDeltaNet: no state read or written (it continues the row before's for one token, outputs
            // unused): 2 x 0.84 MB per padding row and layer. The conv rows still go through the scratch slots
            b.tree[4 * r + 0] = g_dummy_state || r == 0 ? scratch_in : -1;   // (row 0 has no row before)
            const int32_t w[4] = {3 * r, 3 * r + 1, 3 * r + 2, R + r};
            b.conv_idx.insert(b.conv_idx.end(), w, w + 4);
            b.tree[4 * r + 3] = g_dummy_state ? scratch_out : -1;
            b.out_slots.push_back(scratch_out);
            b.out_conv_idx.insert(b.out_conv_idx.end(), w + 1, w + 4);
            b.rows.push_back(r);
        }
        b.topk = topk;
        if (mtp) {
            // a guessed row's own pair (its parent's MTP row in this forward) is not known yet: it
            // sees its parent's path
            std::vector<int> path_of(n, -1);
            for (const item_t & it : items) {
                path_of[it.row] = it.node;
                if (it.grow >= 0) path_of[it.grow] = it.node;
                if (it.grow2 >= 0) path_of[it.grow2] = it.node;
            }
            mtp_fields(b, kv_len, path_of);
        }
        NVTX_PUSH("level");
        result_t res = forward(net, mem, b, arena_level, &tm);
        NVTX_POP();
        n_level_fwd++;
        n_draft_fwd++;
        for (const item_t & it : items) {
            const int c = it.node;
            const float parent_nll = nodes[c].slot >= 0 ? nodes[c].nll : INFINITY;
            int32_t skip = -1;
            int gnode = -1;   // the guessed child's node, when the guess is in c's top-k
            n_level_nodes++;
            if (it.grow >= 0) {
                const float * lp = res.top_lp.data() + (size_t) it.row * topk;
                const int32_t * ids = res.top_ids.data() + (size_t) it.row * topk;
                int j = 0;
                while (j < topk && ids[j] != it.gtok) ++j;
                n_guess_top1 += nodes[c].top1 == it.gtok || ids[std::max_element(lp, lp + topk) - lp] == it.gtok;
                if (j < topk && std::isfinite(lp[j]) && std::isfinite(parent_nll)) {
                    const int g = gnode = add_node(it.gtok, c, nodes[c].nll - lp[j]);
                    nodes[g].kv   = kv_len + it.grow;
                    nodes[g].slot = it.gslot;
                    // the second guess, scored by the first guess's row: it is a node when it is in
                    // that row's top-k (its MTP pair cell is set by add_node once g's row is pushed)
                    float lp2 = -INFINITY;
                    if (it.grow2 >= 0) {
                        const float * lpg = res.top_lp.data() + (size_t) it.grow * topk;
                        const int32_t * idg = res.top_ids.data() + (size_t) it.grow * topk;
                        int j2 = 0;
                        while (j2 < topk && idg[j2] != it.gtok2) ++j2;
                        n_guess2_top1 += idg[std::max_element(lpg, lpg + topk) - lpg] == it.gtok2;
                        if (j2 < topk) lp2 = lpg[j2];
                    }
                    const bool hit2 = std::isfinite(lp2);
                    push_row(res, it.grow, g, nodes[g].nll, hit2 ? it.gtok2 : -1);
                    if (hit2) {
                        const int g2 = add_node(it.gtok2, g, nodes[g].nll - lp2);
                        nodes[g2].kv   = kv_len + it.grow2;
                        nodes[g2].slot = it.gslot2;
                        push_row(res, it.grow2, g2, nodes[g2].nll);
                        n_guess2_hit++;
                        n_level_nodes++;
                    } else if (it.gslot2 >= 0) {
                        free_slots.push_back(it.gslot2);
                    }
                    skip = it.gtok;
                    n_guess_hit++;
                    n_level_nodes++;
                } else {
                    free_slots.push_back(it.gslot);
                    if (it.gslot2 >= 0) free_slots.push_back(it.gslot2);
                }
            }
            push_row(res, it.row, c, parent_nll, skip);
            if (skip >= 0) {
                for (int j = 0; j < mtp_k; ++j) if (nodes[c].mtp_tok[j] == skip) nodes[gnode].mtp_cell = mtp_cell(nodes[c].kv, j);
            }
        }
        trim_heap();
        for (int i : batch) if (nodes[i].slot < 0) nodes[i].evicted = nodes[i].no_slot = true;
    }

    // free the states of expanded nodes with no pending children, then, if the pool still cannot
    // hold the next batch, of those whose best pending child is least likely, never the parents
    // of the candidates the next batch will pop
    void evict() {
        std::unordered_map<int, float> best;
        for (const cand_t & cnd : heap) {
            auto it = best.find(cnd.parent);
            if (it == best.end() || cnd.nll < it->second) best[cnd.parent] = cnd.nll;
        }
        std::vector<cand_t> sorted = heap;
        std::sort(sorted.begin(), sorted.end(), [](const cand_t & a, const cand_t & b) { return b > a; });
        std::unordered_set<int> protect;
        for (int i = 0; i < std::min<int>(rows_per_level(), (int) sorted.size()); ++i) protect.insert(sorted[i].parent);
        std::vector<int> idle, worst;
        for (int i = 0; i < (int) nodes.size(); ++i) {
            if (nodes[i].slot < 0) continue;
            if (!best.count(i)) idle.push_back(i);
            else if (!protect.count(i)) worst.push_back(i);
        }
        const int short_by = std::min(rows_per_level(), mem.n_pool - 2) - (int) free_slots.size() - (int) idle.size();
        std::stable_sort(worst.begin(), worst.end(), [&](int a, int b) { return best[a] > best[b]; });
        if (short_by > 0 && (int) worst.size() > short_by) worst.resize(short_by);
        if (short_by <= 0) worst.clear();
        for (int i : idle)  { free_slots.push_back(nodes[i].slot); nodes[i].slot = -1; nodes[i].evicted = true; }
        for (int i : worst) { free_slots.push_back(nodes[i].slot); nodes[i].slot = -1; nodes[i].evicted = true; }
    }
};

// ---------------------------------------------------------------------------------------------

static void accepted_path(const std::vector<int32_t> & tokens, const std::vector<int> & parents,
                          const std::vector<int32_t> & greedy, int root, std::vector<int> & path, int32_t & bonus) {
    std::unordered_map<int, std::unordered_map<int32_t, int>> children;
    for (int i = root + 1; i < (int) parents.size(); ++i) children[parents[i]][tokens[i]] = i;
    path.clear();
    int cur = root;
    while (true) {
        auto it = children.find(cur);
        if (it == children.end()) break;
        auto jt = it->second.find(greedy[cur]);
        if (jt == it->second.end()) break;
        cur = jt->second;
        path.push_back(cur);
    }
    bonus = greedy[cur];
}

// --accept-ratio: where the walk down the tree stopped short of the target's greedy token, and how
// close the tree's best child was to it (p_child / p_greedy = exp(logit difference))
struct near_t {
    static constexpr int B = 7;
    static constexpr double edge[B] = {0.99, 0.95, 0.9, 0.8, 0.5, 0.2, 0.0};
    long leaf = 0, miss[B] = {}, relaxed = 0;
    double relaxed_nats = 0;
    // stops at a node with no children, by how the accepted path got there
    long leaf_root = 0;        // no tree under the root at all
    long leaf_evaluated = 0;   // the draft evaluated the node but kept no child of it
    long leaf_main = 0;        // every accepted edge was the draft's top-1: the tree just ended here
    long leaf_last_off = 0;    // the last edge was not the draft's top-1: wrong one level up, a sibling saved it
    long leaf_earlier_off = 0; // the last edge was top-1, an earlier one was not
    long main_len[4] = {};     // leaf_main by accepted length: <8, 8-15, 16-31, >=32
    long main_len_sum = 0, off_len_sum = 0;
    long eval[2][2] = {};      // leaf_evaluated by [path left the top-1 line][draft's top-1 here == target's greedy]
};

// accepted_path, except that a node without its greedy child continues through its most likely
// child when that child's probability is at least ratio times the greedy token's (ratio >= 1: never)
static void relaxed_path(const std::vector<int32_t> & tokens, const std::vector<int> & parents, const std::vector<int32_t> & greedy,
                         int root, const std::vector<float> & full, const std::vector<int> & full_row, size_t V, double ratio,
                         const std::vector<int32_t> & top1, std::vector<int> & path, int32_t & bonus, near_t & near) {
    std::unordered_map<int, std::unordered_map<int32_t, int>> children;
    for (int i = root + 1; i < (int) parents.size(); ++i) children[parents[i]][tokens[i]] = i;
    path.clear();
    int cur = root;
    while (true) {
        auto it = children.find(cur);
        if (it == children.end()) {
            near.leaf++;
            if (path.empty()) near.leaf_root++;
            else if (top1[cur] >= 0) {
                near.leaf_evaluated++;
                bool any_off = false;
                for (int n : path) any_off |= top1[parents[n]] != tokens[n];
                near.eval[any_off][top1[cur] == greedy[cur]]++;
            }
            else {
                bool any_off = false;
                for (int n : path) any_off |= top1[parents[n]] != tokens[n];
                const int L = (int) path.size();
                if (!any_off) {
                    near.leaf_main++;
                    near.main_len_sum += L;
                    near.main_len[L < 8 ? 0 : L < 16 ? 1 : L < 32 ? 2 : 3]++;
                } else {
                    near.off_len_sum += L;
                    if (top1[parents[cur]] != tokens[cur]) near.leaf_last_off++;
                    else near.leaf_earlier_off++;
                }
            }
            break;
        }
        auto jt = it->second.find(greedy[cur]);
        if (jt != it->second.end()) { cur = jt->second; path.push_back(cur); continue; }
        const float * l = full.data() + (size_t) full_row[cur] * V;
        int best = -1;
        float best_l = -INFINITY;
        for (const auto & kv : it->second) {
            if (l[kv.first] > best_l || (l[kv.first] == best_l && kv.second < best)) { best_l = l[kv.first]; best = kv.second; }
        }
        const double nats = l[greedy[cur]] - best_l, q = exp(-nats);
        int b = 0;
        while (b < near_t::B - 1 && q < near_t::edge[b]) ++b;
        near.miss[b]++;
        if (ratio >= 1 || q < ratio) break;
        near.relaxed++;
        near.relaxed_nats += nats;
        cur = best;
        path.push_back(cur);
    }
    bonus = greedy[cur];
}

// --relax-gain / --relax-const (lossy, research/2026-12-09-lossy-acceptance.md): the walk takes, at every node,
// argmax over the target's kept set of l + T g + alpha b, b = 0 for tokens that are not children and, for a child,
// 1 (const) or 1 + the tokens the walk accepts below it (gain). alpha = 0 is the exact sample. That is a Gumbel-max draw
// from q ∝ p exp(alpha b / T): q of each emitted token's node is returned in qs (root first, then the path), the tilt
// over the tree as verified
static void relax_walk(const std::vector<int32_t> & tokens, const std::vector<int> & parents, int root,
                       const std::vector<std::vector<kept_t>> & kept, bool gain, double alpha, float T,
                       std::vector<int> & path, int32_t & bonus, std::vector<std::vector<std::array<float, 3>>> * qs) {
    const int n = (int) tokens.size();
    std::vector<std::unordered_map<int32_t, int>> kids(n);
    for (int i = root + 1; i < n; ++i) kids[parents[i]][tokens[i]] = i;
    std::vector<double> V(n, 0.0);
    std::vector<int> next(n, -1);
    std::vector<int32_t> pick(n, -1);
    auto bval = [&](int i, int32_t t) -> double {
        auto it = kids[i].find(t);
        if (it == kids[i].end()) return 0.0;
        return gain ? 1.0 + V[it->second] : 1.0;
    };
    for (int i = n - 1; i >= root; --i) {   // parents come before their children
        const auto & k = kept[i];
        GGML_ASSERT(!k.empty());
        double bs = -INFINITY;
        for (const kept_t & x : k) {
            const double s = (double) x.l + x.g + alpha * bval(i, x.t);
            if (s > bs) { bs = s; pick[i] = x.t; }
        }
        auto it = kids[i].find(pick[i]);
        next[i] = it == kids[i].end() ? -1 : it->second;
        V[i] = next[i] >= 0 ? 1.0 + V[next[i]] : 0.0;
    }
    path.clear();
    int cur = root;
    auto emit_q = [&](int i) {
        if (!qs) return;
        const auto & k = kept[i];
        double m = -INFINITY, mp = -INFINITY;
        std::vector<double> z(k.size()), zp(k.size());
        for (size_t j = 0; j < k.size(); ++j) {
            z[j]  = ((double) k[j].l + alpha * bval(i, k[j].t)) / T;
            zp[j] = (double) k[j].l / T;
            m = std::max(m, z[j]);
            mp = std::max(mp, zp[j]);
        }
        double sum = 0, sp = 0;
        for (size_t j = 0; j < k.size(); ++j) { z[j] = exp(z[j] - m); sum += z[j]; zp[j] = exp(zp[j] - mp); sp += zp[j]; }
        std::vector<std::array<float, 3>> q;   // token, q (the walk's distribution), p (the exact sample's)
        for (size_t j = 0; j < k.size(); ++j) q.push_back({(float) k[j].t, (float) (z[j] / sum), (float) (zp[j] / sp)});
        qs->push_back(std::move(q));
    };
    while (true) {
        emit_q(cur);
        if (next[cur] < 0) break;
        cur = next[cur];
        path.push_back(cur);
    }
    bonus = pick[cur];
}

// --tree-survey: is the draft's probability calibrated against the target, and why do trees end?
struct survey_t {
    static constexpr int B = 10;
    static constexpr double edge[B + 1] = {0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0};
    static int bin(double q) { int b = 0; while (b < B - 1 && q >= edge[b + 1]) ++b; return b; }
    long reach_n[B] = {}, reach_hit[B] = {};     // tree nodes by predicted reach; hit: on the accepted path
    double reach_q[B] = {};
    long conf_n[2][B] = {}, conf_hit[2][B] = {}; // expanded nodes by top-1 prob, [all, reached by the target]
    double conf_q[2][B] = {};
    long end[4][2] = {};                         // steps by [tree end reason][path had no draft error]
    double expected = 0, clean_q = 0;
    long actual = 0, clean = 0, steps = 0;
};

// the Qwen3.8 template's default rendering (reasoning_effort xhigh); the draft's LoRA is healed on
// prompts rendered this way
static std::string chat_text(const std::string & user) {
    return "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, "
           "validate key assumptions, consider plausible alternatives, and prioritize correctness, "
           "consistency, and clarity in the final answer.<|im_end|>\n"
           "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

static std::string piece(const llama_vocab * vocab, llama_token t) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, true);
    return n > 0 ? std::string(buf, n) : std::string();
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    std::vector<llama_token> out(text.size() + 16);
    int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), out.data(), (int) out.size(), add_special, true);
    if (n < 0) { out.resize(-n); n = llama_tokenize(vocab, text.c_str(), (int) text.size(), out.data(), (int) out.size(), add_special, true); }
    out.resize(n);
    return out;
}

struct args_t {
    std::string target, draft, lora, prompt, prompt_file, pool_type = "bf16", type_k = "f16", type_v = "f16";
    float lora_scale = 1.0f;
    // q8_0 suits A (long rows); B's rows are only rank wide, where q8_0's vector kernel idles most threads
    std::string lora_type_a = "keep", lora_type_b = "f16";
    double min_gain = 0.0;
    int extra = 0;                 // leaves added to the verify only (drafter_t::extra)
    int extra_rows = 0;
    int extra_rows_res = 0;        // --resident-extra-rows (drafter_t::extra_rows_res)
    // most tree rows a verification can carry: the budget, or with extras up to --extra-rows in all
    int tree_rows() const {
        if (extra <= 0) return budget;
        return extra_rows > 0 ? std::max(budget, std::min(budget + extra, extra_rows)) : budget + extra;
    }
    float extra_mtp_nll = 0.5f;
    bool extra_heap = true;
    int extra_ctx_full = 0, extra_ctx_off = 0;
    bool spec_probe = false;
    std::string spec_dump;
    // --adapt-temp T: draft at temperature T while the last --adapt-window steps ran below --adapt-tps tok/s
    float adapt_temp = -1.0f, adapt_tps = 0.0f;
    int adapt_window = 8;
    bool tree_survey = false;
    bool ddtree = false;            // set by dflash.h's ddtree_prepare: engine_t::dd_tree drafts, not drafter_t
    std::string dist_dump;
    double accept_ratio = 0.0;     // > 0: measure near-tie misses; < 1: also accept them (not greedy decoding)
    double relax_alpha = 0.0;      // --relax-gain / --relax-const ALPHA: lossy walk (relax_walk); sampled decoding with --top-k
    bool   relax_gain = true;
    std::string q_dump;            // --q-dump FILE: per prompt, each output token's sampling distribution (JSONL)
    int n_gen = 128, budget = 128, depth = 17, width = 8, pool = 16, topk = 16, n_ctx = 4096, chunk = 512, slots = 2;
    int resident = 0;              // --stream: target layers kept in VRAM (-1: as many as fit)
    int resident_margin = 192;     // MiB --resident auto leaves for compute buffers and CUDA graphs
    bool elastic = false;          // --elastic: streamed target layers kept in the cache cells the sequence has not reached
    bool no_prefetch = false;      // --no-prefetch: the target's first streamed layers are not copied during drafting
    bool draft_vocab_copy = false; // --draft-vocab-copy: the cut head is a copy (else, under --residual-head, a view)
    int  elastic_margin = 1024;    // --elastic-margin: cells of growth allowed before the layout is redone
    bool resident_head = false;    // --stream: target lm_head kept in VRAM
    std::string draft_skip;         // comma-separated decoder layers the draft passes through
    bool residual = false;          // -m holds the streamed matrices as residuals over -md
    bool residual_head = false;     // and its lm_head too (llama-residual --head)
    std::string residual_shared;    // --residual-shared REGEX: these target matrices are the draft's, not residuals
    bool check_serial = false;      // compare with this engine's own token-by-token greedy decoding
    std::string kl_base;            // llama-perplexity --kl-divergence-base file: score the target against it
    int kl_chunks = 0;              // 0: all of the file's chunks
    std::string kl_dump;            // --kl-dump FILE: --kl-base's per-token KLs as float32, in scoring order (and FILE.nll: target and base NLL pairs)
    std::string kl_text;            // --kl-text: long-context KL against another run of this target (kl_text_eval)
    std::string kl_write, kl_ref;   // --kl-write: store this run's log-probs; --kl-ref: score against a stored run
    int kl_rows = 256;              // --kl-rows: rows scored at the end of each -c chunk
    bool kl_mode() const { return !kl_base.empty() || !kl_text.empty(); }
    std::string bench;              // JSONL of {"name", "prompt", "chat"}: generate each, print totals
    bool mtp = false;               // the draft's MTP block guesses grandchildren (drafter_t::mtp)
    std::string mtp_from;           // --mtp-from FILE: the draft's MTP block (layer n_layer) read from FILE, for a draft without one
    int mtp_k = 1;                  // MTP rows per expanded node (its most likely children)
    int mtp_len = 1;                // guesses chained per popped node (drafter_t::mtp_len)
    int rows = 0;                   // rows per level forward (0: width x (1 + mtp_len))
    std::string draft_vocab;        // ranked token ids, one per line: the draft's lm_head is cut to the first draft_vocab_n
    int draft_vocab_n = 0;
    float temp = 0.0f;              // > 0: sampled decoding at this temperature (noise_t)
    int top_k = 0, draft_top_k = -1;   // draft: -1 = the target's
    float top_p = 1.0f, draft_top_p = -1.0f;
    bool draft_blind = false;
    uint64_t seed = 0;
    float draft_temp = 1.0f;        // --draft-temp: the draft's top-k sharpened to this temperature
    float draft_temp_tie = -1.0f;   // --draft-temp-tie: temperature when the top two tie (<0: same as --draft-temp)
    // --sampling: set up for sampled requests (noise tables, candidate buffers up to --max-top-k) even when
    // the default --temp is 0, so a server can take each request's temperature and top-k
    bool sampling = false;
    int max_top_k = 64;
    int prefix_cache = 0;           // --prefix-cache: recurrent-state checkpoints kept for prefix reuse (0: off)
    int ckpt_every = 4096;          // --ckpt-every: also checkpoint at multiples of this inside a prefill
    bool ckpt_end = false;          // --ckpt-end 1: also checkpoint at the prompt's own end. Saves up to a chunk of
                                    // prefill per turn, but a resume there batches the prefill differently
                                    // from a cold run, so outputs stop matching cold runs (near-tie flips)
    bool stream = false, draft_head_host = false, chat = false, check = false, verbose = false, log = false, no_fuse = false;
};

// extra (if set) is offered each argument this parser does not know, with a way to take its value; it
// returns false for one it does not know either
using extra_arg_t = std::function<bool(const std::string &, const std::function<std::string()> &)>;

// a: the defaults to parse over (the server's differ from the research tool's, e.g. its q8_0 KV cache)
static args_t parse(int argc, char ** argv, const extra_arg_t & extra = nullptr, args_t a = args_t()) {
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) DIE("missing value for %s", s.c_str()); return argv[++i]; };
        if      (s == "-m")             a.target = next();
        else if (s == "-md")            a.draft = next();
        else if (s == "--lora")         a.lora = next();
        else if (s == "--lora-scale")   a.lora_scale = std::stof(next());
        else if (s == "--lora-type-a")  a.lora_type_a = next();
        else if (s == "--lora-type-b")  a.lora_type_b = next();
        else if (s == "-p")             a.prompt = next();
        else if (s == "-f")             a.prompt_file = next();
        else if (s == "-n")             a.n_gen = std::stoi(next());
        else if (s == "--budget")       a.budget = std::stoi(next());
        else if (s == "--depth")        a.depth = std::stoi(next());
        else if (s == "--width")        a.width = std::stoi(next());
        else if (s == "--pool")         a.pool = std::stoi(next());
        else if (s == "--topk")         a.topk = std::stoi(next());
        else if (s == "--pool-type")    a.pool_type = next();
        else if (s == "-ctk" || s == "--cache-type-k") a.type_k = next();
        else if (s == "-ctv" || s == "--cache-type-v") a.type_v = next();
        else if (s == "--slots")        a.slots = std::stoi(next());
        else if (s == "--resident")     { const std::string v = next(); a.resident = v == "auto" ? -1 : std::stoi(v); }
        else if (s == "--resident-margin") a.resident_margin = std::stoi(next());
        else if (s == "--elastic")      a.elastic = true;
        else if (s == "--no-prefetch")  a.no_prefetch = true;
        else if (s == "--draft-vocab-copy") a.draft_vocab_copy = true;
        else if (s == "--no-graph-cache") g_graph_cache = false;
        else if (s == "--elastic-margin") a.elastic_margin = std::stoi(next());
        else if (s == "--resident-head") a.resident_head = true;
        else if (s == "--min-gain")     a.min_gain = std::stod(next());
        else if (s == "--extra")        a.extra = std::stoi(next());
        else if (s == "--extra-mtp-nll") a.extra_mtp_nll = std::stof(next());
        else if (s == "--extra-rows")   a.extra_rows = std::stoi(next());
        else if (s == "--resident-extra-rows") a.extra_rows_res = std::stoi(next());
        else if (s == "--extra-no-heap") a.extra_heap = false;
        else if (s == "--extra-ctx-full") a.extra_ctx_full = std::stoi(next());
        else if (s == "--extra-ctx-off")  a.extra_ctx_off = std::stoi(next());
        else if (s == "--spec-probe")   a.spec_probe = true;
        else if (s == "--spec-dump")    { a.spec_dump = next(); a.spec_probe = true; }
        else if (s == "--adapt-temp")   a.adapt_temp = std::stof(next());
        else if (s == "--adapt-tps")    a.adapt_tps = std::stof(next());
        else if (s == "--adapt-window") a.adapt_window = std::stoi(next());
        else if (s == "--accept-ratio") a.accept_ratio = std::stod(next());
        else if (s == "--relax-gain")   { a.relax_alpha = std::stod(next()); a.relax_gain = true; }
        else if (s == "--relax-const")  { a.relax_alpha = std::stod(next()); a.relax_gain = false; }
        else if (s == "--q-dump")       a.q_dump = next();
        else if (s == "--tree-survey")  a.tree_survey = true;
        else if (s == "--dist-dump")    a.dist_dump = next();
        else if (s == "--draft-temp")   a.draft_temp = std::stof(next());
        else if (s == "--draft-skip")   a.draft_skip = next();
        else if (s == "--draft-temp-tie") a.draft_temp_tie = std::stof(next());
        else if (s == "-c")             a.n_ctx = std::stoi(next());
        else if (s == "--stream")       a.stream = true;
        else if (s == "--residual")     a.residual = true;
        else if (s == "--residual-head") a.residual_head = true;
        else if (s == "--residual-shared") a.residual_shared = next();
        else if (s == "--check-serial") a.check_serial = true;
        else if (s == "--kl-base")      a.kl_base = next();
        else if (s == "--kl-chunks")    a.kl_chunks = std::stoi(next());
        else if (s == "--kl-dump")      a.kl_dump = next();
        else if (s == "--kl-text")      a.kl_text = next();
        else if (s == "--kl-write")     a.kl_write = next();
        else if (s == "--kl-ref")       a.kl_ref = next();
        else if (s == "--kl-rows")      a.kl_rows = std::stoi(next());
        else if (s == "--bench")        a.bench = next();
        else if (s == "--mtp")          a.mtp = true;
        else if (s == "--mtp-from")     a.mtp_from = next();
        else if (s == "--mtp-k")        a.mtp_k = std::stoi(next());
        else if (s == "--mtp-len")      a.mtp_len = std::stoi(next());
        else if (s == "--rows")         a.rows = std::stoi(next());
        else if (s == "--draft-head-host") a.draft_head_host = true;
        else if (s == "--draft-vocab")  a.draft_vocab = next();
        else if (s == "--draft-vocab-n") a.draft_vocab_n = std::stoi(next());
        else if (s == "--chat")         a.chat = true;
        else if (s == "--temp")         a.temp = std::stof(next());
        else if (s == "--seed")         a.seed = std::stoull(next());
        else if (s == "--top-k")        a.top_k = std::stoi(next());
        else if (s == "--top-p")        a.top_p = std::stof(next());
        else if (s == "--draft-top-k")  a.draft_top_k = std::stoi(next());
        else if (s == "--draft-top-p")  a.draft_top_p = std::stof(next());
        else if (s == "--draft-blind")  a.draft_blind = true;
        else if (s == "--check-greedy") a.check = true;
        else if (s == "--no-fuse")      a.no_fuse = true;
        else if (s == "-v")             a.verbose = true;
        else if (s == "--log")          a.log = true;
        else if (s == "--sampling")     a.sampling = true;
        else if (s == "--max-top-k")    a.max_top_k = std::stoi(next());
        else if (s == "--prefix-cache") a.prefix_cache = std::stoi(next());
        else if (s == "--ckpt-every")   a.ckpt_every = std::stoi(next());
        else if (s == "--chunk")        a.chunk = std::stoi(next());   // prefill batch size (positions, aligned)
        else if (s == "--ckpt-end")     a.ckpt_end = std::stoi(next()) != 0;
        else if (!extra || !extra(s, next)) DIE("unknown argument %s", s.c_str());
    }
    if (a.target.empty()) DIE("usage: %s -m target.gguf [-md draft.gguf] [--lora a.gguf] -p prompt ...", argv[0]);
    if (!a.prompt_file.empty()) {
        std::ifstream f(a.prompt_file);
        std::stringstream ss; ss << f.rdbuf();
        a.prompt = ss.str();
    }
    return a;
}


// ---------------------------------------------------------------------------------------------
// engine: models, cache and drafter loaded once, then one generation at a time

// what may change from one request to the next; the defaults come from the command line
struct gen_params {
    int      n_gen = 128;
    float    temp = 0.0f;           // > 0: sampled decoding (noise_t)
    int      top_k = 0;             // > 0 with temp: candidate mode
    float    top_p = 1.0f;
    int      draft_top_k = -1;      // -1: the target's
    float    draft_top_p = -1.0f;   // < 0: the target's
    bool     draft_blind = false;
    uint64_t seed = 0;
    float    draft_temp = 1.0f;
    float    draft_temp_tie = -1.0f;
    double   min_gain = 0.0;
};

static gen_params default_gen_params(const args_t & a) {
    gen_params g;
    g.n_gen = a.n_gen;
    g.temp = a.temp;
    g.top_k = a.top_k;
    g.top_p = a.top_p;
    g.draft_top_k = a.draft_top_k;
    g.draft_top_p = a.draft_top_p;
    g.draft_blind = a.draft_blind;
    g.seed = a.seed;
    g.draft_temp = a.draft_temp;
    g.draft_temp_tie = a.draft_temp_tie;
    g.min_gain = a.min_gain;
    return g;
}

// one generation's output and counters
struct gen_t {
    std::vector<int32_t> out;
    std::vector<std::vector<std::array<float, 3>>> qs;   // --q-dump: per output token, (token, q, p) over its kept set
    double t_prefill = 0, t_gen = 0, t_draft = 0, t_target = 0, spec_len = 0;
    int steps = 0;
    long accepted = 0, n_expanded = 0, n_agree = 0, n_spec_hit = 0, n_path_hit = 0, n_leaf = 0;
    long n_extra_acc = 0;        // --extra: accepted tokens that were extra leaves
    long n_tree_rows = 0;        // tree rows verified (chain excluded), over all steps
    long n_draft_fwd = 0;        // draft forwards (chain and level), over all steps
    long n_adapt = 0;            // --adapt-temp: steps drafted at the adapted temperature
    bool context_full = false;   // stopped because the next tree would not fit in n_ctx
    bool stopped = false;        // the token callback asked to stop
    int n_reused = 0;            // prompt tokens restored from a prefix checkpoint instead of prefilled
};

// the tokens a step adds to the output (the first is the prefill's); return false to stop after them
using on_tokens_t = std::function<bool(const int32_t * tokens, size_t n)>;

// Holds references between its own members (the target_t and drafter_t to its nets and memory,
// the residual target to the draft), so it is never copied or moved once loaded.
struct engine_t {
    args_t args;
    ggml_backend_dev_t gpu_dev = nullptr;
    ggml_backend_t gpu = nullptr, cpu = nullptr;
    // the draft's own CPU backend, one thread: its CPU splits are embedding lookups of a few rows, three per level
    // forward, and a multi-threaded CPU backend starts its threads on every graph compute (~90 us each)
    ggml_backend_t cpu1 = nullptr;
    size_t free_at_start = 0, total_vram = 0;
    net_t target, draft;
    bool self_draft = true;
    net_t * dnet = nullptr;
    lora_t lora;
    noise_tab_t noise_t_tab, noise_d_tab;
    // --draft-vocab as a view (net_t::view_head): each head row's token, both heads; empty: row = token
    std::vector<int32_t> head_perm, head_row_of;
    memory_t mem;
    const llama_vocab * vocab = nullptr;
    std::unique_ptr<target_t>   tgt;
    std::unique_ptr<streamer_t> streamer;
    std::unique_ptr<drafter_t>  drf;
    int E = 0;
    gen_params defaults;
    // --dflash (specexec-hybrid.cpp): target layers whose inputs the streamer keeps (set before load), and the
    // hook that gets them: batch rows of the last target forward, holding consecutive positions from pos
    std::vector<int> feat_layers;
    std::function<void(const std::vector<int> & rows, int pos)> on_feat;
    // DDTree mode (args.ddtree): a tree below the root at pos (parents index its own tokens, -1 the root,
    // parents first) in place of the drafter's; on_start sees where each generation resumes (0: a fresh
    // cache), so the DFlash2 draft drops the features it holds past there; extra_vram (set before load) is
    // what the DFlash2 draft will allocate after load, kept out of --resident auto's budget
    std::function<void(int pos, int32_t anchor, std::vector<int32_t> & tok, std::vector<int> & par)> dd_tree;
    std::function<void(int start)> on_start;
    size_t extra_vram = 0;
    // research counters, accumulated over generations (--accept-ratio, --tree-survey)
    near_t near;
    survey_t sv;
    std::string dist_name;   // --dist-dump: the current prompt's name
    std::unordered_map<int32_t, std::vector<float>> res_rows, base_rows;   // --dist-dump: lm_head rows as floats

    engine_t() = default;
    engine_t(const engine_t &) = delete;
    engine_t & operator=(const engine_t &) = delete;

    ~engine_t() {
        if (target.sched) ggml_backend_sched_free(target.sched);
        if (!self_draft && draft.sched) ggml_backend_sched_free(draft.sched);
        if (mem.buf) ggml_backend_buffer_free(mem.buf);
        if (mem.ctx) ggml_free(mem.ctx);
    }

    // sampled requests need the noise tables and candidate buffers that load() set up
    bool sampling() const { return args.temp > 0 || args.sampling; }

    // empty if this engine can run p, else why not
    std::string check(const gen_params & p) const {
        if (p.n_gen < 1) return "n_gen must be at least 1";
        if (p.temp < 0) return "temperature must be >= 0";
        if (p.temp == 0) return "";
        if (!sampling()) return "sampled decoding needs --temp or --sampling at startup";
        if (p.top_p <= 0 || p.top_p > 1) return "top_p must be in (0, 1]";
        if (p.top_p < 1.0f && p.top_k <= 0) return "top_p needs top_k (its candidates come from the top-k)";
        if (p.top_k < 0) return "top_k must be >= 0";
        if (p.top_k > 0) {
            if (!streamer) return "top_k needs --stream";
            if (p.top_k > streamer->cand_max) return "top_k above --max-top-k (" + std::to_string(streamer->cand_max) + ")";
            const int dk = p.draft_top_k >= 0 ? p.draft_top_k : p.top_k;
            if (dk <= 0) return "draft top_k must be > 0";
            if (args.mtp && !p.draft_blind && !noise_d_tab.tab) return "this engine has no draft noise table";
        } else {
            if (!noise_t_tab.tab || !noise_d_tab.tab) return "temperature without top_k needs --temp > 0 and --top-k 0 at startup";
        }
        return "";
    }

    void load(const args_t & a) {
        args = a;
        defaults = default_gen_params(args);
        g_draft_temp = args.draft_temp;
        g_draft_temp_tie = args.draft_temp_tie;

        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!getenv("SPX_SYNC_UPLOADS")) g_gpu_async = gpu;
        cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

        // free VRAM before anything is loaded: once the models are, cudaMemGetInfo under WSL can
        // report 0 free with gigabytes unused, so --resident auto counts our own allocations instead
        ggml_backend_dev_memory(gpu_dev, &free_at_start, &total_vram);

        auto make_net = [&](const std::string & path, bool stream, bool head_host, bool head_resident = false, bool load_mtp = false,
                            ggml_backend_t host = nullptr) {
            net_t net;
            net.lm = load_model(path, stream, head_host, head_resident, load_mtp);
            net.hp = read_hparams(*net.lm);
            ggml_backend_t backends[2] = { gpu, host ? host : cpu };
            net.sched = ggml_backend_sched_new(backends, nullptr, 2, GRAPH_MAX, false, true);
            return net;
        };

        if (!args.stream && (args.resident != 0 || args.resident_head)) DIE("--resident and --resident-head need --stream");
        target = make_net(args.target, args.stream, false, args.resident_head);
        self_draft = args.draft.empty();
        if (!self_draft) {
            if (!args.draft_head_host && !getenv("SPX_DRAFT_CPU_MT")) {
                cpu1 = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
                ggml_backend_cpu_set_n_threads(cpu1, 1);
            }
            draft = make_net(args.draft, false, args.draft_head_host, false, args.mtp, cpu1);
            if (!getenv("SPX_NO_ZC_EMBD")) zero_copy_embd(draft);
            if (!same_arch(target.hp, draft.hp)) DIE("draft and target architectures differ");
        }
        if (!args.mtp_from.empty()) {
            if (self_draft || !args.mtp) DIE("--mtp-from needs -md and --mtp");
            attach_mtp(draft, args.mtp_from, ggml_backend_dev_buffer_type(gpu_dev));
        }
        if (args.mtp) {
            if (self_draft || !args.stream) DIE("--mtp needs -md and --stream");
            const auto & ls = draft.m().layers;
            if ((int) ls.size() <= draft.hp.n_layer || !ls[draft.hp.n_layer].nextn.eh_proj || !ls[draft.hp.n_layer].wq) {
                DIE("--mtp: %s has no MTP block", args.draft.c_str());
            }
            draft.hp.recr.push_back(false);  // the MTP block is an attention layer
        }
        dnet = self_draft ? &target : &draft;
        if (!args.draft_skip.empty()) {
            if (self_draft || !args.stream) DIE("--draft-skip needs -md and --stream");
            g_draft_skip.assign(dnet->hp.n_layer, 0);
            int n_skip = 0;
            for (const char * q = args.draft_skip.c_str(); *q; ) {
                char * e = nullptr;
                const long il = strtol(q, &e, 10);
                if (e == q || il < 0 || il >= dnet->hp.n_layer || (*e && *e != ',')) DIE("--draft-skip: bad layer list");
                n_skip += !g_draft_skip[il];
                g_draft_skip[il] = 1;
                q = *e ? e + 1 : e;
            }
            g_skip_net = dnet;
            fprintf(stderr, "draft: skipping %d of %d decoder layers (%s)\n", n_skip, dnet->hp.n_layer, args.draft_skip.c_str());
        }
        if (args.residual) {
            if (self_draft) DIE("--residual needs -md (the residual's base)");
            std::unordered_map<std::string, ggml_tensor *> by_name;
            for (const auto & [name, t] : draft.m().tensors_by_name) by_name[name] = t;
            const std::regex mats(std::string("^blk\\.[0-9]+\\.") + STREAMED_MATS + "$");
            for (const auto & [name, t] : target.m().tensors_by_name) {
                if (!std::regex_match(name, mats)) continue;
                auto it = by_name.find(name);
                if (it == by_name.end() || !ggml_are_same_shape(it->second, t)) DIE("--residual: %s has no draft counterpart", name.c_str());
                target.base_w[t] = it->second;
            }
            if (!args.residual_shared.empty()) {
                const std::regex sh(args.residual_shared);
                size_t bytes = 0;
                for (const auto & [t, bt] : target.base_w) {
                    if (!std::regex_search(ggml_get_name(t), sh)) continue;
                    target.shared_w.insert(t);
                    bytes += ggml_nbytes(t);
                }
                if (target.shared_w.empty()) DIE("--residual-shared: no target matrix matches %s", args.residual_shared.c_str());
                fprintf(stderr, "residual: %zu matrices shared with the draft (%.0f MiB not streamed)\n",
                        target.shared_w.size(), bytes / 1048576.0);
            }
            target.base = &draft;
            if (args.residual_head) {
                if (!ggml_are_same_shape(target.m().output, draft.m().output) || !draft.m().output->buffer ||
                    ggml_backend_buffer_is_host(draft.m().output->buffer)) {
                    DIE("--residual-head needs the draft's lm_head in VRAM with the target's shape");
                }
                target.base_w[target.m().output] = draft.m().output;
            }
            fprintf(stderr, "residual: %zu target matrices add the draft's\n", target.base_w.size());
        }
        if (args.residual_head && !args.residual) DIE("--residual-head needs --residual");
        if (!args.residual_shared.empty() && !args.residual) DIE("--residual-shared needs --residual");
        // only the draft: a streamed target multiplies staged copies, which are never adjacent, and a
        // resident one keeps the per-linear products of stock llama.cpp it is checked against
        if (args.ddtree && (!self_draft || args.mtp || !args.lora.empty() || !args.draft_vocab.empty() || args.residual)) {
            DIE("DDTree mode drafts with DFlash2 alone: no -md, --mtp, --lora, --draft-vocab or --residual");
        }
        if (!args.no_fuse && !args.ddtree) {
            dnet->init_fused();
            fprintf(stderr, "draft: %zu weight runs fused\n", dnet->fused.size());
        }
        if (!args.lora.empty()) {
            auto lora_type = [](const std::string & t) {
                if (t == "keep") return GGML_TYPE_COUNT;
                if (t == "f32")  return GGML_TYPE_F32;
                if (t == "f16")  return GGML_TYPE_F16;
                if (t == "bf16") return GGML_TYPE_BF16;
                if (t == "q8_0") return GGML_TYPE_Q8_0;
                DIE("--lora-type-a/-b: keep, f32, f16, bf16 or q8_0");
            };
            lora.load(args.lora, dnet->m(), args.lora_scale, ggml_backend_dev_buffer_type(gpu_dev), lora_type(args.lora_type_a),
                      lora_type(args.lora_type_b));
            dnet->lora = &lora;
        }
        if (!args.draft_vocab.empty()) {
            // the cut head replaces the draft's lm_head, so a LoRA on the head would be dropped silently
            if (self_draft || (dnet->lora && dnet->lora->ab.count(dnet->m().output->name))) DIE("--draft-vocab needs -md and no LoRA on the lm_head");
            std::ifstream f(args.draft_vocab);
            if (!f) DIE("cannot open %s", args.draft_vocab.c_str());
            std::vector<int32_t> ids;
            std::unordered_set<int32_t> seen;
            for (int32_t t; (args.draft_vocab_n <= 0 || (int) ids.size() < args.draft_vocab_n) && f >> t;) {
                if (seen.insert(t).second) ids.push_back(t);
            }
            // end-of-generation tokens must stay proposable, whatever the list's order
            const llama_vocab * dv = llama_model_get_vocab(dnet->lm);
            for (int t = 0; t < llama_vocab_n_tokens(dv); ++t) {
                if (llama_vocab_is_eog(dv, t) && seen.insert(t).second) ids.push_back(t);
            }
            // under --residual-head the target's head is the draft's plus a residual in host memory, which can be
            // stored in the same row order: the cut is then a view of the draft's head (--draft-vocab-copy: a copy)
            const bool view = args.residual && args.residual_head && !args.draft_vocab_copy && !self_draft &&
                              ggml_backend_buffer_is_host(target.m().output->buffer) &&
                              ggml_are_same_shape(target.m().output, draft.m().output);
            if (view) {
                head_perm = dnet->view_head(ids, ggml_backend_dev_buffer_type(gpu_dev));
                ggml_tensor * T = target.m().output;   // pinned host memory: reorder its rows the same way
                const size_t rb = T->nb[1];
                std::vector<uint8_t> old((const uint8_t *) T->data, (const uint8_t *) T->data + ggml_nbytes(T));
                for (size_t i = 0; i < head_perm.size(); ++i) memcpy((uint8_t *) T->data + i * rb, old.data() + (size_t) head_perm[i] * rb, rb);
            } else {
                dnet->cut_head(ids, ggml_backend_dev_buffer_type(gpu_dev));
            }
            fprintf(stderr, "draft vocab: lm_head cut to %zu of %lld rows (%.0f MiB, %s)\n", ids.size(),
                    (long long) dnet->m().output->ne[1], ggml_nbytes(dnet->head) / 1048576.0,
                    view ? "a view of the draft's head; both heads' rows reordered" : "a copy");
        }

        // noise tables for sampled requests: candidate mode (--top-k) needs only the draft's, for its
        // MTP guesses; full-vocabulary mode (--temp with --top-k 0) both. --sampling sets up the
        // candidate mode, which every sampled request then uses unless the startup --temp chose the other
        if (sampling() && args.ddtree) {
            // the target samples its candidate set (streamer_t::cand_max) with g_noise; nothing else is needed
            if (args.temp > 0 && args.top_k <= 0) DIE("DDTree mode samples in candidate mode: --temp needs --top-k");
            fprintf(stderr, "sampling: T %.3f, seed %llu, top-k %d top-p %.3f, up to top-k %d\n", args.temp, (unsigned long long) args.seed,
                    args.top_k, args.top_p, std::max(args.top_k, args.sampling ? args.max_top_k : 0));
        } else if (sampling()) {
            if (self_draft) DIE("--temp and --sampling need -md");
            const int V = (int) target.m().output->ne[1];
            if (draft.m().output->ne[1] != V) DIE("--temp: draft and target vocabularies differ");
            if (args.top_p < 1.0f && args.top_k <= 0 && args.temp > 0) DIE("--top-p needs --top-k (its candidates come from the top-k)");
            const bool cand = args.top_k > 0 || args.temp == 0;
            if (cand) {
                if (!args.stream) DIE("--top-k needs --stream");
                if (args.temp > 0 && (args.draft_top_k >= 0 ? args.draft_top_k : args.top_k) <= 0) DIE("--top-k: --draft-top-k must be > 0");
                if (args.mtp && !args.draft_blind) {
                    // the MTP guesses run in the draft's graph, so their noise needs the draft's VRAM table
                    noise_d_tab.init((int) dnet->out()->ne[1], dnet->head ? dnet->head_tok : std::vector<int32_t>(), ggml_backend_dev_buffer_type(gpu_dev));
                }
                fprintf(stderr, "sampling: T %.3f, seed %llu, top-k %d top-p %.3f (draft: top-k %d top-p %.3f), up to top-k %d, MTP noise table %.0f MiB\n",
                        args.temp, (unsigned long long) args.seed, args.top_k, args.top_p,
                        args.draft_top_k >= 0 ? args.draft_top_k : args.top_k, args.draft_top_p >= 0 ? args.draft_top_p : args.top_p,
                        std::max(args.top_k, args.sampling ? args.max_top_k : 0),
                        noise_d_tab.tab ? ggml_nbytes(noise_d_tab.tab) / 1048576.0 : 0.0);
            } else {
                noise_t_tab.init(V, head_perm, ggml_backend_dev_buffer_type(gpu_dev));
                noise_d_tab.init((int) dnet->out()->ne[1], dnet->head ? dnet->head_tok : std::vector<int32_t>(), ggml_backend_dev_buffer_type(gpu_dev));
                fprintf(stderr, "sampling: T %.3f, seed %llu, noise tables %.0f MiB\n", args.temp, (unsigned long long) args.seed,
                        (ggml_nbytes(noise_t_tab.tab) + ggml_nbytes(noise_d_tab.tab)) / 1048576.0);
            }
        }

        auto cache_type = [](const std::string & t, const char * what) {
            if (t == "f32")  return GGML_TYPE_F32;
            if (t == "f16")  return GGML_TYPE_F16;
            if (t == "bf16") return GGML_TYPE_BF16;
            if (t == "q8_0") return GGML_TYPE_Q8_0;
            if (t == "q5_1") return GGML_TYPE_Q5_1;
            if (t == "q4_0") return GGML_TYPE_Q4_0;
            DIE("%s: f32, f16, bf16, q8_0, q5_1 or q4_0", what);
        };
        const ggml_type pool_type = cache_type(args.pool_type, "--pool-type");
        if (pool_type == GGML_TYPE_Q4_0) DIE("--pool-type: f32, f16, bf16, q8_0 or q5_1");
        if (args.type_k == "q5_1" || args.type_v == "q5_1") DIE("-ctk/-ctv: f32, f16, bf16, q8_0 or q4_0");
        mem.init(target.hp, args.n_ctx, args.pool + 2, pool_type, cache_type(args.type_k, "-ctk"), cache_type(args.type_v, "-ctv"),
                 ggml_backend_dev_buffer_type(gpu_dev));
        if (args.mtp) {
            if (args.mtp_k < 1 || args.mtp_k > 4) DIE("--mtp-k: 1 to 4");
            if (args.mtp_len < 1 || args.mtp_len > 2) DIE("--mtp-len: 1 or 2");
            if (args.mtp_len > 1 && args.mtp_k > 1) DIE("--mtp-len 2 needs --mtp-k 1");
            const int rpl = args.rows > 0 ? args.rows : (1 + args.mtp_len) * args.width;
            mem.init_mtp(draft.hp, ggml_backend_dev_buffer_type(gpu_dev),
                         mem.n_ctx + (args.mtp_k + (args.mtp_len > 1)) * (args.depth * rpl + 2));
        }
        fprintf(stderr, "cache: %.2f GiB (n_ctx %d, pool %d): KV %s/%s %.0f MiB, pool %s %.0f MiB, MTP KV %.0f MiB\n",
                ggml_backend_buffer_get_size(mem.buf) / 1073741824.0, mem.n_ctx, mem.n_pool, ggml_type_name(mem.type_k),
                ggml_type_name(mem.type_v), mem.bytes_kv / 1048576.0, args.pool_type.c_str(), mem.bytes_pool / 1048576.0,
                mem.mtp_buf ? ggml_backend_buffer_get_size(mem.mtp_buf) / 1048576.0 : 0.0);
        if (mem.rot_k || mem.rot_v) fprintf(stderr, "cache: Hadamard rotation K %d, V %d\n",
                                            mem.rot_k ? (int) mem.rot_k->ne[0] : 0, mem.rot_v ? (int) mem.rot_v->ne[0] : 0);

        vocab = llama_model_get_vocab(target.lm);

        tgt.reset(new target_t{target, mem, nullptr, {}, {}});
        if (args.stream) {
            streamer.reset(new streamer_t{target, mem});
            streamer->perm = head_perm;
            size_t budget = 0;
            if (args.resident < 0) {
                // free at start less what we have put in VRAM since, less a margin for the compute
                // buffers and CUDA graphs allocated on first use; past the free VRAM the driver on
                // Windows/WSL spills to host memory and every kernel slows several-fold
                auto on_gpu = [](const net_t & n) {
                    size_t b = 0;
                    for (const auto & [name, t] : n.m().tensors_by_name) {
                        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) b += ggml_nbytes(t);
                    }
                    return b;
                };
                size_t used = on_gpu(target) + (self_draft ? 0 : on_gpu(draft)) + ggml_backend_buffer_get_size(mem.buf);
                if (lora.buf) used += ggml_backend_buffer_get_size(lora.buf);
                used += extra_vram;
                const size_t margin = (size_t) args.resident_margin << 20;
                budget = free_at_start > used + margin ? free_at_start - used - margin : 0;
                fprintf(stderr, "resident auto: %.0f MiB free at start, %.0f used by models, LoRA and cache, %.0f margin: "
                        "%.0f MiB for the streamer\n", free_at_start / 1048576.0, used / 1048576.0, margin / 1048576.0,
                        budget / 1048576.0);
            }
            if (!args.kl_base.empty()) streamer->n_full = std::max(512, args.n_ctx / 2);  // a chunk scores n_ctx - 1 - n_ctx/2 rows
            else if (!args.kl_text.empty()) streamer->n_full = args.kl_rows;
            else if (args.accept_ratio > 0 || !args.dist_dump.empty()) streamer->n_full = std::max(args.chunk, args.tree_rows() + args.depth + 2);  // prefill rows too
            if (args.residual_head) streamer->head_base = draft.m().output;
            streamer->feat_layers = feat_layers;
            if (sampling() && (args.top_k > 0 || args.temp == 0)) streamer->cand_max = std::max(args.top_k, args.sampling ? args.max_top_k : 0);
            streamer->init(gpu_dev, args.slots, std::max({args.chunk, args.tree_rows() + args.depth + 2, args.kl_base.empty() ? 0 : args.n_ctx, args.kl_rows}), args.resident, budget);  // --kl-base forwards a whole chunk
            tgt->streamer = streamer.get();
        }
        if (args.accept_ratio > 0 && !streamer) DIE("--accept-ratio needs --stream");
        g_kept_on = args.relax_alpha > 0 || !args.q_dump.empty() || getenv("SPX_RELAX_DUMP");
        if (g_kept_on && !streamer) DIE("--relax-gain, --relax-const and --q-dump need --stream");
        if (const char * rd = getenv("SPX_RELAX_DUMP")) {
            if (!streamer) DIE("SPX_RELAX_DUMP needs --stream (records only sampled decoding with --top-k)");
            g_relax = fopen(rd, "w");
            if (!g_relax) DIE("cannot write %s", rd);
        }
        if (!args.dist_dump.empty()) {
            if (!streamer) DIE("--dist-dump needs --stream");
            g_dist = fopen(args.dist_dump.c_str(), "w");
            if (!g_dist) DIE("cannot write %s", args.dist_dump.c_str());
            g_dist_h = fopen((args.dist_dump + ".h.bin").c_str(), "wb");
            if (!g_dist_h) DIE("cannot write %s.h.bin", args.dist_dump.c_str());
        }
        if (args.kl_mode()) {
            // the KL evaluation needs only the target, and its streamer sized for it
            if (!streamer) DIE("--kl-base and --kl-text need --stream");
            set_sampling(defaults);
            return;
        }
        drf.reset(new drafter_t{*dnet, mem, args.budget, args.depth, args.width, args.topk, {}, {}, {}, {}});
        if (!self_draft && !getenv("SPX_SHARED_LEVEL_SCHED")) {
            ggml_backend_t bk[2] = { gpu, cpu1 ? cpu1 : cpu };
            drf->arena_level.sched = ggml_backend_sched_new(bk, nullptr, 2, GRAPH_MAX, false, true);
        }
        for (int t = 0; t < llama_vocab_n_tokens(vocab); ++t) if (llama_vocab_is_eog(vocab, t)) drf->eos.insert(t);
        drf->min_gain = args.min_gain;
        drf->extra = args.extra;
        drf->extra_rows = args.extra_rows;
        drf->extra_rows_res = args.extra_rows_res;
        drf->extra_mtp_nll = args.extra_mtp_nll;
        drf->extra_heap = args.extra_heap;
        drf->extra_ctx_full = args.extra_ctx_full;
        drf->extra_ctx_off = args.extra_ctx_off;
        drf->spec_probe = args.spec_probe;
        if (!args.spec_dump.empty()) {
            drf->spec_cap = 256;
            g_spec = fopen(args.spec_dump.c_str(), "w");
            if (!g_spec) DIE("cannot write %s", args.spec_dump.c_str());
        }
        drf->mtp = args.mtp;
        drf->mtp_k = args.mtp_k;
        drf->mtp_len = args.mtp_len;
        drf->rows = args.rows;
        if (drf->rows > 0 && drf->rows < args.width) DIE("--rows: at least --width");
        E = target.hp.n_embd;

        // the startup sampling settings are live during the warmup, as they were before requests
        // could change them: the warmup's graphs are the ones the default requests run
        set_sampling(defaults);
        if (!args.ddtree) {
            // warm the draft's CUDA graphs: ggml captures a graph only after two identical calls in a
            // row, so each padded chain length would otherwise launch ~2000 kernels singly twice per
            // generation. Chains at position 0 with no levels (min_gain infinite); what they write
            // (KV and MTP cells from 0, pool slots) is overwritten before anything reads it
            std::vector<int32_t> wt, wp, w1;
            for (int npad = 8; npad <= 64 && npad <= mem.n_ctx / 4; npad *= 2) {
                for (int rep = 0; rep < 2; ++rep) {
                    drf->min_gain = INFINITY;
                    drf->chain_h.assign((size_t) npad * E, 0.0f);
                    drf->build(0, std::vector<int32_t>(npad, 0), wt, wp, w1);
                }
            }
            drf->min_gain = args.min_gain;
        }
    }

    // makes p's sampling settings the live ones: g_noise, which nets add noise in their graphs, the
    // draft's sharpening. Columns of the noise tables were filled for one (seed, T); a change
    // invalidates them all
    void set_sampling(const gen_params & p) {
        const bool changed = g_noise.T != p.temp || g_noise.seed != p.seed;
        g_noise.top_k  = p.temp > 0 ? p.top_k : 0;
        g_noise.top_p  = p.top_p;
        g_noise.dtop_k = p.draft_top_k >= 0 ? p.draft_top_k : p.top_k;
        g_noise.dtop_p = p.draft_top_p >= 0 ? p.draft_top_p : p.top_p;
        g_noise.blind  = p.temp > 0 && p.top_k > 0 && p.draft_blind;
        g_noise.init(p.temp, p.seed, (int) target.m().output->ne[1]);
        const bool cand = g_noise.cand();
        target.noise = p.temp > 0 && !cand ? &noise_t_tab : nullptr;
        dnet->noise  = p.temp > 0 && (!cand || (args.mtp && !g_noise.blind)) && noise_d_tab.tab ? &noise_d_tab : nullptr;
        if (changed) {
            noise_t_tab.clear();
            noise_d_tab.clear();
        }
        g_draft_temp = p.draft_temp;
        g_draft_temp_tie = p.draft_temp_tie;
        if (drf) drf->min_gain = p.min_gain;
    }

    const std::vector<float> & head_row(bool res, int32_t t) {
        auto & cache = res ? res_rows : base_rows;
        auto it = cache.find(t);
        if (it != cache.end()) return it->second;
        const ggml_tensor * W = res ? target.m().output : draft.m().output;
        const auto * tr = ggml_get_type_traits(W->type);
        if (!tr->to_float) DIE("--dist-dump: cannot dequantize the head's type");
        if (!head_perm.empty() && head_row_of.empty()) {
            head_row_of.resize(head_perm.size());
            for (size_t i = 0; i < head_perm.size(); ++i) head_row_of[head_perm[i]] = (int32_t) i;
        }
        const size_t row = head_perm.empty() ? (size_t) t : (size_t) head_row_of[t];   // both heads' rows are permuted
        std::vector<uint8_t> raw(W->nb[1]);
        if (res) memcpy(raw.data(), (const char *) W->data + row * W->nb[1], W->nb[1]);
        else ggml_backend_tensor_get(W, raw.data(), row * W->nb[1], W->nb[1]);
        std::vector<float> y(W->ne[0]);
        tr->to_float(raw.data(), y.data(), W->ne[0]);
        return cache[t] = std::move(y);
    }

    // --prefix-cache: the committed recurrent state (and the MTP chain's hidden state) at a position,
    // copied to host RAM. Attention and MTP K/V are masked by position, so with this a sequence can
    // resume at pos as long as cells [0, pos) still hold its tokens
    struct ckpt_t {
        int pos = 0;
        std::vector<std::vector<uint8_t>> conv, ssm;
        std::vector<float> chain_h;
        uint64_t used = 0;
    };
    std::vector<ckpt_t> ckpts;
    std::vector<int32_t> kv_tokens;   // the prompt whose K/V fill the low cells (generated tokens come after)
    uint64_t ckpt_clock = 0;

    void save_prefix(int pos, const float * h_last) {
        for (auto & c : ckpts) if (c.pos == pos) { c.used = ++ckpt_clock; return; }
        ckpt_t * c = nullptr;
        if ((int) ckpts.size() < args.prefix_cache) {
            ckpts.emplace_back();
            c = &ckpts.back();
        } else {
            c = &*std::min_element(ckpts.begin(), ckpts.end(), [](const ckpt_t & a, const ckpt_t & b) { return a.used < b.used; });
        }
        c->pos = pos;
        c->used = ++ckpt_clock;
        c->conv.resize(mem.conv.size());
        c->ssm.resize(mem.ssm.size());
        for (size_t il = 0; il < mem.conv.size(); ++il) {
            if (!mem.conv[il]) continue;
            c->conv[il].resize(ggml_nbytes(mem.conv[il]));
            c->ssm[il].resize(ggml_nbytes(mem.ssm[il]));
            ggml_backend_tensor_get(mem.conv[il], c->conv[il].data(), 0, c->conv[il].size());
            ggml_backend_tensor_get(mem.ssm[il], c->ssm[il].data(), 0, c->ssm[il].size());
        }
        if (h_last) c->chain_h.assign(h_last, h_last + E);
        else c->chain_h.clear();
    }

    // restores the furthest checkpoint the prompt extends (leaving at least one token to prefill) and
    // returns its position, or 0. Cells from there on get the new tokens, so later checkpoints go
    int restore_prefix(const std::vector<llama_token> & prompt) {
        size_t L = 0;
        while (L < prompt.size() && L < kv_tokens.size() && prompt[L] == kv_tokens[L]) ++L;
        const ckpt_t * best = nullptr;
        for (const auto & c : ckpts) {
            if ((size_t) c.pos <= L && (size_t) c.pos < prompt.size() && (!best || c.pos > best->pos)) best = &c;
        }
        const int start = best ? best->pos : 0;
        if (best) {
            for (size_t il = 0; il < mem.conv.size(); ++il) {
                if (!mem.conv[il]) continue;
                ggml_backend_tensor_set(mem.conv[il], best->conv[il].data(), 0, best->conv[il].size());
                ggml_backend_tensor_set(mem.ssm[il], best->ssm[il].data(), 0, best->ssm[il].size());
            }
            drf->chain_h = best->chain_h;
        }
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt_t & c) { return c.pos > start; }), ckpts.end());
        kv_tokens.assign(prompt.begin(), prompt.end());
        return start;
    }

    // --elastic: cells past the committed sequence that a step can touch (the tree, its levels, the chain)
    int elastic_reserve() const {
        return std::max(args.tree_rows(), (args.depth - 1) * drf->rows_per_level()) + 2 + args.depth;
    }

    // --elastic: lay the cache tail out for a sequence that reaches `need` cells before the next call.
    // Attention reads whole KV_BUCKET widths, so the tail starts at a bucket boundary past need (and the
    // margin); weights in cells the mask hides could still be NaN as K/V. Cells from tail_lo on no longer
    // hold a cached prompt, so prefix reuse is cut there
    void elastic_fit(int need) {
        if (!args.elastic || !streamer) return;
        const int lo = streamer->set_tail(std::min(mem.n_ctx, GGML_PAD(need + args.elastic_margin, KV_BUCKET)));
        if ((int) kv_tokens.size() > lo) kv_tokens.resize(lo);
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt_t & c) { return c.pos > lo; }), ckpts.end());
    }

    // one generation from a fresh cache; counters of the drafter and the target are reset first.
    // p must pass check(). on_tokens (if set) sees the output as it grows, at most p.n_gen tokens
    gen_t generate(const std::vector<llama_token> & prompt, const gen_params & p, const on_tokens_t & on_tokens = nullptr) {
        GGML_ASSERT(drf && check(p).empty());
        set_sampling(p);
        auto dot = [](const std::vector<float> & a, const float * b) {
            double z = 0;
            for (size_t i = 0; i < a.size(); ++i) z += (double) a[i] * b[i];
            return z;
        };
        gen_t g;
        elastic_fit((int) prompt.size() + elastic_reserve());
        // --prefix-cache: resume from the latest checkpoint the prompt extends, else start fresh
        const int start = args.prefix_cache > 0 ? restore_prefix(prompt) : 0;
        if (start == 0) mem.clear_committed();
        if (on_start) on_start(start);
        g.n_reused = start;
        drf->n_early_stops = 0;
        drf->n_orphan_pops = 0;
        drf->tm = {};
        drf->n_guess = drf->n_guess_hit = drf->n_guess_top1 = drf->n_level_fwd = drf->n_level_nodes = 0;
        drf->n_extra = drf->n_extra_mtp = drf->n_rows = 0;
        drf->n_spec_steps = 0;
        std::fill(std::begin(drf->n_spec_hit), std::end(drf->n_spec_hit), 0);
        drf->n_guess2 = drf->n_guess2_hit = drf->n_guess2_top1 = 0;
        const double t0 = now_s();
        std::vector<float> prompt_h;
        const int N = (int) prompt.size();
        // checkpoints inside the prefill: every ckpt_every, and the last chunk boundary before the end,
        // the furthest point a cold run passes through too (so resuming there is exact)
        const int last_boundary = (N - 1) / args.chunk * args.chunk;
        int chunk_lo = start;
        auto on_chunk = [&](int end) {
            if (on_feat) {
                std::vector<int> rows(end - chunk_lo);
                std::iota(rows.begin(), rows.end(), 0);
                on_feat(rows, chunk_lo);
            }
            chunk_lo = end;
            if (args.prefix_cache <= 0 || end >= N) return;
            if (end % args.ckpt_every == 0 || end == last_boundary) {
                save_prefix(end, args.mtp ? prompt_h.data() + prompt_h.size() - E : nullptr);
            }
        };
        int32_t first = tgt->prefill(std::vector<int32_t>(prompt.begin() + start, prompt.end()), start, args.chunk,
                                     args.mtp ? &prompt_h : nullptr, on_chunk);
        if (args.mtp) {
            // MTP context: (h_{q-1}, t_q) at every prompt position (h_{-1} = 0, or the checkpoint's at a
            // resume), then the first generated token pairs with the last prompt position
            std::vector<float> h((size_t) (N - start) * E, 0.0f);
            if (start > 0) std::copy(drf->chain_h.begin(), drf->chain_h.end(), h.begin());
            std::copy(prompt_h.begin(), prompt_h.end() - E, h.begin() + E);
            drf->mtp_commit(h, std::vector<int32_t>(prompt.begin() + start, prompt.end()), start);
            drf->chain_h.assign(prompt_h.end() - E, prompt_h.end());
        }
        if (args.prefix_cache > 0 && args.ckpt_end) save_prefix(N, args.mtp ? drf->chain_h.data() : nullptr);
        g.t_prefill = now_s() - t0;

        int prefix_len = (int) prompt.size();
        std::vector<int32_t> chain = {first};
        std::deque<std::pair<double, double>> adapt_hist;   // --adapt-temp: (tokens, seconds) of the last steps
        std::vector<int32_t> & out = g.out;
        out = {first};
        g.qs.clear();
        if (g_kept_on) {
            // the first token is the prefill's last row's sample: q = p over that row's kept set
            std::vector<std::array<float, 3>> q;
            if (streamer && !streamer->kept_rows.empty() && !streamer->kept_rows.back().empty()) {
                const auto & k = streamer->kept_rows.back();
                double m = -INFINITY, sum = 0;
                for (const kept_t & x : k) m = std::max(m, (double) x.l);
                for (const kept_t & x : k) sum += exp(((double) x.l - m) / g_noise.T);
                for (const kept_t & x : k) {
                    const float pr = (float) (exp(((double) x.l - m) / g_noise.T) / sum);
                    q.push_back({(float) x.t, pr, pr});
                }
            }
            g.qs.push_back(std::move(q));
            if (streamer) streamer->kept_rows.clear();
        }
        if (args.verbose) fprintf(stderr, "%s", piece(vocab, first).c_str());
        if (on_tokens && !on_tokens(out.data(), 1)) g.stopped = true;
        const double t1 = now_s();
        while (!g.stopped && (int) out.size() < p.n_gen && !drf->eos.count(out.back())) {
            if (args.elastic && streamer) {
                const int need = prefix_len + (int) chain.size() + elastic_reserve();
                if (GGML_PAD(need, KV_BUCKET) > streamer->tail_lo) elastic_fit(need);
            }
            if (streamer) drf->n_res = streamer->n_tail + (int) std::count(streamer->static_res.begin(), streamer->static_res.end(), true);
            // the verify's first layers stream while the tree is drafted (--no-prefetch: they wait for the verify)
            if (streamer && !args.no_prefetch) {
                g_after_launch = [this] { streamer->prefetch(); };
            }
            if (prefix_len + (int) chain.size() + std::max(args.tree_rows(), (args.depth - 1) * drf->rows_per_level()) + 2 > mem.n_ctx) {
                if (args.verbose || !on_tokens) fprintf(stderr, "\ncontext full\n");
                g.context_full = true;
                break;
            }
            if (args.adapt_temp > 0) {
                // the window's tok/s (draft + verify time); the request's temperature until it has 2 steps
                double wt = 0, wn = 0;
                for (const auto & h : adapt_hist) { wn += h.first; wt += h.second; }
                const bool slow = adapt_hist.size() >= 2 && wn < args.adapt_tps * wt;
                g_draft_temp = slow ? args.adapt_temp : p.draft_temp;
                g.n_adapt += slow;
            }
            const double a = now_s();
            const long fwd0 = drf->n_draft_fwd;
            std::vector<int32_t> tree_tok;
            std::vector<int> tree_par;
            std::vector<int32_t> top1;
            NVTX_PUSH("draft");
            if (args.ddtree) {
                const int root = (int) chain.size() - 1;
                std::vector<int32_t> dt;
                std::vector<int> dp;
                dd_tree(prefix_len + root, chain.back(), dt, dp);
                tree_tok = chain;
                for (int i = 0; i <= root; ++i) tree_par.push_back(i - 1);
                for (size_t k = 0; k < dt.size(); ++k) {
                    tree_tok.push_back(dt[k]);
                    tree_par.push_back(dp[k] < 0 ? root : (int) chain.size() + dp[k]);
                }
                top1.assign(tree_tok.size(), -1);
            } else {
                drf->build(prefix_len, chain, tree_tok, tree_par, top1);
            }
            NVTX_POP();
            const double b = now_s();
            NVTX_PUSH("verify");
            std::vector<float> vh;
            std::vector<int> vrow;
            g_after_launch_join();   // the prefetch is issued before the verify (none if no full draft forward ran: DDTree)
            std::vector<int32_t> greedy = tgt->verify(tree_tok, tree_par, prefix_len, (int) chain.size(), args.mtp ? &vh : nullptr,
                                                      on_feat ? &vrow : nullptr);
            NVTX_POP();
            const double c = now_s();
            const size_t chain_len = chain.size();
            std::vector<int> path;
            int32_t bonus;
            std::vector<std::vector<std::array<float, 3>>> step_q;
            if (args.accept_ratio > 0) {
                relaxed_path(tree_tok, tree_par, greedy, (int) chain.size() - 1, tgt->full, tgt->full_row,
                             ggml_nelements(streamer->lg0), args.accept_ratio, top1, path, bonus, near);
            } else if (g_kept_on && g_noise.cand() && !tgt->kept_node.empty()) {
                relax_walk(tree_tok, tree_par, (int) chain.size() - 1, tgt->kept_node, args.relax_gain, args.relax_alpha,
                           g_noise.T, path, bonus, &step_q);
                if (args.relax_alpha == 0) {
                    // the exact walk: must be accepted_path's
                    std::vector<int> p2;
                    int32_t b2;
                    accepted_path(tree_tok, tree_par, greedy, (int) chain.size() - 1, p2, b2);
                    GGML_ASSERT(p2 == path && b2 == bonus);
                }
            } else {
                if (args.relax_alpha > 0) DIE("--relax-gain / --relax-const need sampled decoding with --top-k");
                accepted_path(tree_tok, tree_par, greedy, (int) chain.size() - 1, path, bonus);
            }
            if (g_relax && !tgt->kept_node.empty()) {
                // S nodes accepted base_rows cutoff topk draft_temp; per node "parent token sample n (l t g)*", then
                // "D nll n (l t g)*": the draft node behind this row: its nll and, once expanded, the draft's kept set
                const int root = (int) chain.size() - 1, nn = (int) tree_tok.size() - root;
                float theta = -INFINITY;
                for (int i = root + 1; i < (int) tree_tok.size(); ++i) theta = std::max(theta, drf->out_nll[i]);
                fprintf(g_relax, "S %d %zu %d %g %d %g\n", nn, path.size(), drf->n_out_base - root, theta, args.topk, g_draft_temp);
                for (int i = root; i < (int) tree_tok.size(); ++i) {
                    const auto & kn = tgt->kept_node[i];
                    fprintf(g_relax, "%d %d %d %zu", i == root ? -1 : tree_par[i] - root, tree_tok[i], greedy[i], kn.size());
                    for (const auto & k : kn) fprintf(g_relax, " %.5g %d %.5g", k.l, k.t, k.g);
                    fputc('\n', g_relax);
                    const dnode_t & dn = drf->nodes[drf->out_id[i]];
                    fprintf(g_relax, "D %.6g %zu", drf->out_nll[i], dn.dkept.size());
                    for (const auto & k : dn.dkept) fprintf(g_relax, " %.5g %d %.5g", k.l, k.t, k.g);
                    fputc('\n', g_relax);
                }
            }
            if (g_dist) {
                // the draft's and target's next-token distributions at each position the target
                // really visited and the draft expanded. The KL and TV group tokens outside the
                // draft's top-k into one bucket, so both are lower bounds
                const size_t V = ggml_nelements(streamer->lg0);
                std::vector<int> on = {(int) chain_len - 1};
                on.insert(on.end(), path.begin(), path.end());
                std::vector<double> p(V);
                std::vector<int> order(V);
                for (size_t k = 0; k < on.size(); ++k) {
                    const int i = on[k];
                    const dnode_t & nd = drf->nodes[drf->out_id[i]];
                    if (nd.dist_ids.empty()) continue;
                    const float * l = tgt->full.data() + (size_t) tgt->full_row[i] * V;
                    fwrite(nd.dist_h.data(), sizeof(float), E, g_dist_h);
                    fwrite(vh.data() + (size_t) i * E, sizeof(float), E, g_dist_h);
                    const float mx = *std::max_element(l, l + V);
                    double z = 0;
                    for (size_t t = 0; t < V; ++t) z += p[t] = exp((double) l[t] - mx);
                    for (size_t t = 0; t < V; ++t) p[t] /= z;
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + 8, order.end(), [&](int a, int b) { return p[a] > p[b]; });
                    std::vector<std::pair<float, int32_t>> d;
                    for (size_t j = 0; j < nd.dist_ids.size(); ++j) if (std::isfinite(nd.dist_lp[j])) d.push_back({nd.dist_lp[j], nd.dist_ids[j]});
                    std::sort(d.begin(), d.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                    double kl = 0, tv = 0, ps = 0, qs = 0, q_greedy = -1;
                    int rank = -1;
                    for (size_t j = 0; j < d.size(); ++j) {
                        const double q = exp((double) d[j].first), pt = p[d[j].second];
                        ps += pt; qs += q;
                        tv += fabs(pt - q);
                        if (pt > 0) kl += pt * log(pt / q);
                        if (d[j].second == greedy[i]) { rank = (int) j; q_greedy = q; }
                    }
                    const double pr = std::max(0.0, 1.0 - ps), qr = std::max(1e-12, 1.0 - qs);
                    tv = 0.5 * (tv + fabs(pr - qr));
                    if (pr > 0) kl += pr * log(pr / qr);
                    nlohmann::json tt = nlohmann::json::array(), dd = nlohmann::json::array();
                    for (int j = 0; j < 8; ++j) tt.push_back({order[j], piece(vocab, order[j]), p[order[j]]});
                    for (size_t j = 0; j < std::min<size_t>(8, d.size()); ++j) dd.push_back({d[j].second, piece(vocab, d[j].second), exp((double) d[j].first), p[d[j].second]});
                    // each contender's logit from the four combinations of hidden state and head:
                    // draft logit + res*h_draft is the head-only rescore; base*h_target is the target's
                    // hidden state through the draft's head; base + res on h_target must equal the target
                    nlohmann::json cands = nlohmann::json::array();
                    double head_err = 0;
                    const float * ht = vh.data() + (size_t) i * E;
                    for (const auto & dj : d) {
                        const auto & wr = head_row(true, dj.second);
                        const auto & wb = head_row(false, dj.second);
                        const double res_d = dot(wr, nd.dist_h.data()), res_t = dot(wr, ht), base_t = dot(wb, ht), base_d = dot(wb, nd.dist_h.data());
                        head_err = std::max(head_err, fabs(base_t + res_t - (double) l[dj.second]));
                        cands.push_back({dj.second, dj.first, base_d, res_d, base_t, res_t, l[dj.second]});
                    }
                    const nlohmann::json rec = {{"name", dist_name}, {"step", g.steps}, {"depth", k}, {"idx", out.size() - 1 + k}, {"c", cands}, {"head_err", head_err},
                                                {"greedy", greedy[i]}, {"draft_rank", rank}, {"q_greedy", q_greedy}, {"kl", kl}, {"tv", tv},
                                                {"reach", exp(-(double) drf->out_nll[i])}, {"stop", k + 1 == on.size()}, {"target", tt}, {"draft", dd}};
                    fprintf(g_dist, "%s\n", rec.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
                }
                // why acceptance ended here: the node it stopped at, and where the target's next
                // token stood among the candidates when the tree ended
                const int stop = path.empty() ? (int) chain_len - 1 : path.back();
                const int sid = drf->out_id[stop];
                const dnode_t & sn = drf->nodes[sid];
                const int32_t want = greedy[stop];
                int rank = -1;
                double q_raw = -1, q_sharp = -1, cand_reach = -1;
                long pops = -1;
                if (!sn.dist_ids.empty()) {
                    std::vector<float> sl = sn.dist_lp;
                    if (g_draft_temp != 1.0f || g_draft_temp_tie >= 0) sharpen_top_lp(sl, (int) sl.size(), g_draft_temp);
                    for (size_t j = 0; j < sn.dist_ids.size(); ++j) {
                        if (sn.dist_ids[j] != want || !std::isfinite(sn.dist_lp[j])) continue;
                        rank = 0;
                        for (float x : sn.dist_lp) rank += std::isfinite(x) && x > sn.dist_lp[j];
                        q_raw = exp((double) sn.dist_lp[j]);
                        q_sharp = exp((double) sl[j]);
                        const float cn = sn.nll - sl[j];
                        cand_reach = exp(-(double) cn);
                        pops = 1;
                        for (const cand_t & h : drf->heap) pops += h.nll < cn;
                    }
                }
                bool made = false, any_off = false;
                for (const dnode_t & x : drf->nodes) made |= &x != &sn && x.parent == sid && x.token == want;
                for (int n : path) any_off |= top1[tree_par[n]] != tree_tok[n];
                float best_left = INFINITY;
                bool in_heap = false;
                for (const cand_t & h : drf->heap) {
                    best_left = std::min(best_left, h.nll);
                    in_heap |= h.parent == sid && h.token == want;
                }
                const nlohmann::json st = {{"kind", "stop"}, {"name", dist_name}, {"step", g.steps}, {"accepted", path.size()},
                    {"reach", exp(-(double) sn.nll)}, {"expanded", !sn.dist_ids.empty()}, {"evicted", sn.evicted},
                    {"parent_evicted", !path.empty() && drf->nodes[sn.parent].evicted}, {"eos", drf->eos.count(sn.token) > 0},
                    {"end_reason", drf->end_reason}, {"tree", tree_tok.size() - chain_len}, {"want", want}, {"want_piece", piece(vocab, want)},
                    {"top1", sn.top1}, {"rank", rank}, {"q_raw", q_raw}, {"q_sharp", q_sharp}, {"cand_reach", cand_reach}, {"pops", pops},
                    {"made", made}, {"any_off", any_off}, {"no_slot", sn.no_slot}, {"in_heap", in_heap}, {"best_left", std::isfinite(best_left) ? exp(-(double) best_left) : 0.0}};
                fprintf(g_dist, "%s\n", st.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
            }
            if (on_feat) {
                // the root and the accepted nodes: what the next step's tokens before its root are
                std::vector<int> rows = {vrow[chain_len - 1]};
                for (int i : path) rows.push_back(vrow[i]);
                on_feat(rows, prefix_len + (int) chain_len - 1);
            }
            for (size_t i = 0; i < top1.size(); ++i) {
                if (top1[i] >= 0) { g.n_expanded++; g.n_agree += top1[i] == greedy[i]; }
            }
            {
                // would a next tree drafted during this verification, assuming the draft's own
                // most likely path and bonus, have been the right one?
                std::unordered_map<int, std::unordered_map<int32_t, int>> kids;
                for (size_t i = chain.size(); i < tree_tok.size(); ++i) kids[tree_par[i]][tree_tok[i]] = (int) i;
                int cur = (int) chain.size() - 1;
                std::vector<int> spath;
                while (top1[cur] >= 0 && kids[cur].count(top1[cur])) { cur = kids[cur][top1[cur]]; spath.push_back(cur); }
                const int32_t sbonus = top1[cur];
                g.n_spec_hit += spath == path && sbonus == bonus;
                g.n_path_hit += spath == path;
                g.n_leaf += top1[cur] < 0;
                g.spec_len += (double) spath.size();
            }
            if (args.tree_survey) {
                const int root = (int) chain_len - 1;
                std::vector<char> on(tree_tok.size(), 0);
                on[root] = 1;
                for (int i : path) on[i] = 1;
                for (size_t i = chain_len; i < tree_tok.size(); ++i) {
                    const double q = exp(-drf->out_nll[i]);
                    const int k = survey_t::bin(q);
                    sv.reach_n[k]++; sv.reach_q[k] += q; sv.reach_hit[k] += on[i];
                    sv.expected += q;
                }
                for (size_t i = root; i < tree_tok.size(); ++i) {
                    if (top1[i] < 0) continue;
                    const double c = exp(drf->out_top1_lp[i]);
                    const int k = survey_t::bin(c);
                    const bool right = top1[i] == greedy[i];
                    sv.conf_n[0][k]++; sv.conf_q[0][k] += c; sv.conf_hit[0][k] += right;
                    if (on[i]) { sv.conf_n[1][k]++; sv.conf_q[1][k] += c; sv.conf_hit[1][k] += right; }
                }
                bool clean = true;
                for (int n : path) clean &= top1[tree_par[n]] == tree_tok[n];
                const int stop = path.empty() ? root : path.back();
                if (top1[stop] >= 0 && top1[stop] != greedy[stop]) clean = false;
                sv.end[drf->end_reason][clean]++;
                if (clean) { sv.clean++; sv.clean_q += exp(-drf->out_nll[stop]); }
                sv.actual += (long) path.size();
                sv.steps++;
            }
            prefix_len += (int) chain.size();
            chain.clear();
            for (int i : path) chain.push_back(tree_tok[i]);
            chain.push_back(bonus);
            for (size_t i = 0; i < chain.size(); ++i) {
                if (drf->eos.count(chain[i])) { chain.resize(i + 1); break; }
            }
            if (g_kept_on) {
                step_q.resize(chain.size());
                for (auto & q : step_q) g.qs.push_back(std::move(q));
                tgt->kept_node.clear();
            }
            if (args.mtp) {
                // the new chain's token i pairs with the hidden state at the position before it: the
                // old root's for the first, then the accepted path's
                drf->chain_h.clear();
                for (size_t i = 0; i < chain.size(); ++i) {
                    const int node = i == 0 ? (int) chain_len - 1 : path[i - 1];
                    drf->chain_h.insert(drf->chain_h.end(), vh.begin() + (size_t) node * E, vh.begin() + (size_t) (node + 1) * E);
                }
            }

            const size_t n_before = out.size();
            for (int32_t t : chain) {
                out.push_back(t);
                if (args.verbose) fprintf(stderr, "%s", piece(vocab, t).c_str());
            }
            g.steps++;
            g.t_draft += b - a;
            g.t_target += c - b;
            g.accepted += (long) path.size();
            g.n_tree_rows += (long) (tree_tok.size() - chain_len);
            g.n_draft_fwd += drf->n_draft_fwd - fwd0;
            if (!args.ddtree) for (int n : path) g.n_extra_acc += n >= drf->n_out_base;
            if (drf->spec_probe) {
                const std::pair<int, int32_t> reached = {drf->out_id[path.empty() ? (int) chain_len - 1 : path.back()], bonus};
                const int r = (int) (std::find(drf->spec.begin(), drf->spec.end(), reached) - drf->spec.begin());
                const int lim[6] = {1, 2, 4, 8, 16, 64};
                drf->n_spec_steps++;
                for (int j = 0; j < 6; ++j) drf->n_spec_hit[j] += r < lim[j];
                if (g_spec) {
                    // candidate: nll, kind, depth below the root, parent's nll, parent's top-1 prob (-1: a leaf)
                    const auto & nd = drf->nodes;
                    const int rp = nd[drf->root].pos;
                    nlohmann::json c = nlohmann::json::array();
                    for (size_t k = 0; k < drf->spec.size(); ++k) {
                        const dnode_t & pn = nd[drf->spec[k].first];
                        c.push_back({drf->spec_nll[k], drf->spec_kind[k], pn.pos - rp + 1, pn.nll, pn.top1 >= 0 ? exp(pn.top1_lp) : -1.0});
                    }
                    double expect = 0;
                    for (size_t i = chain_len; i < tree_tok.size(); ++i) expect += exp(-drf->out_nll[i]);
                    const dnode_t & en = nd[reached.first];
                    const nlohmann::json rec = {{"name", dist_name}, {"step", g.steps}, {"acc", path.size()}, {"rows", tree_tok.size() - chain_len},
                        {"expect", expect}, {"r", r < (int) drf->spec.size() ? r : -1}, {"end_depth", en.pos - rp}, {"end_expanded", en.top1 >= 0},
                        {"end_guess", en.guess >= 0}, {"c", c}};
                    fprintf(g_spec, "%s\n", rec.dump().c_str());
                }
            }
            if (args.verbose) {
                fprintf(stderr, "\n  [step %d: %zu tree nodes, accepted %zu, draft %.0f ms, target %.0f ms]\n",
                        g.steps, tree_tok.size() - chain_len, path.size(), (b - a) * 1e3, (c - b) * 1e3);
            }
            const size_t n_new = std::min(out.size(), (size_t) p.n_gen) - std::min(n_before, (size_t) p.n_gen);
            adapt_hist.push_back({(double) (out.size() - n_before), c - a});
            if ((int) adapt_hist.size() > args.adapt_window) adapt_hist.pop_front();
            if (on_tokens && n_new > 0 && !on_tokens(out.data() + n_before, n_new)) g.stopped = true;
        }
        g.t_gen = now_s() - t1;
        if ((int) out.size() > p.n_gen) out.resize(p.n_gen);
        if (g.qs.size() > out.size()) g.qs.resize(out.size());
        return g;
    }
};
