// DFlash2 block-diffusion draft and the DDTree best-first tree over its selector lattice, shared by
// llama-specexec-ddtree (DDTree alone) and llama-specexec-hybrid --dflash (a DDTree seed for the drafter).
// Needs llama-common (common_batch) and the internal headers (the draft borrows the target's tensors).
#pragma once
#include "engine.h"
#include "common.h"
#include "llama-ext.h"

struct dflash_t {
    llama_model *   m   = nullptr;
    llama_context * ctx = nullptr;
    common_batch    blk, inj;
    int block = 0, top_k = 0, n_embd = 0, n_feat = 0, E = 0;
    std::vector<int> layers;
    llama_token mask = 0;
    std::vector<float> fbuf, lat;
    double t_inject = 0, t_draft = 0;

    // features of n tokens at positions pos..pos+n-1, row i at feats + i * n_feat * E
    void inject(const float * feats, int n, int pos) {
        const double t0 = now_s();
        const int n_ub = (int) llama_n_ubatch(ctx);
        for (int o = 0; o < n; o += n_ub) {
            const int k = std::min(n_ub, n - o);
            inj.clear();
            for (int i = 0; i < k; ++i) {
                const llama_pos p = pos + o + i;
                const llama_pos pa[4] = { p, p, p, 0 };
                inj.add_embd({ feats + (size_t) (o + i) * n_feat * E, 1, (size_t) n_feat * E }, pa, 0, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, inj.get()) != 0) DIE("dflash: injection failed");
        }
        t_inject += now_s() - t0;
    }

    // the lattice of the block anchored at pos (anchor's own position): rows 1..block-1, each top_k ids then
    // top_k x top_k scores (predecessor-major); the block's KV is dropped again
    void draft(llama_token anchor, int pos, std::vector<float> & lat) {
        const double t0 = now_s();
        blk.clear();
        for (int i = 0; i < block; ++i) blk.add(i == 0 ? anchor : mask, pos + i, 0, false);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, blk.get()) != 0) DIE("dflash: draft failed");
        const float * l = llama_get_embeddings_nextn(ctx);
        if (!l) DIE("dflash: no lattice");
        const int row = top_k + top_k * top_k;
        lat.resize((size_t) (block - 1) * row);
        for (int i = 1; i < block; ++i) std::copy_n(l + (size_t) i * n_embd, row, lat.begin() + (size_t) (i - 1) * row);
        llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1);
        t_draft += now_s() - t0;
    }
};

// opens a DFlash2 draft (weights and metadata); dflash_init then gives it what it borrows and its context
static void dflash_open(dflash_t & df, const std::string & path, int E) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    df.m = llama_model_load_from_file(path.c_str(), mp);
    if (!df.m) DIE("cannot load %s", path.c_str());
    df.top_k = llama_model_dflash_selector_top_k(df.m);
    if (df.top_k <= 0) DIE("%s is not a DFlash2 draft (no selector)", path.c_str());
    char buf[64];
    df.block = llama_model_meta_val_str(df.m, "dflash.block_size", buf, sizeof(buf)) >= 0 ? atoi(buf) : 16;
    const int32_t * ids = llama_model_target_layer_ids(df.m);
    for (uint32_t i = 0; i < llama_model_target_layer_ids_n(df.m); ++i) df.layers.push_back(ids[i]);
    df.n_feat = (int) df.layers.size();
    df.n_embd = llama_model_n_embd(df.m);
    df.E = E;
    df.mask = llama_vocab_mask(llama_model_get_vocab(df.m));
}

// tok_embd and output (the lm_head, which must be in VRAM) come from `host` when the draft has none
static void dflash_init(dflash_t & df, const llama_model & host, int n_ctx, int n_batch) {
    if (!df.m->tok_embd) df.m->tok_embd = host.tok_embd;
    if (!df.m->output)   df.m->output   = host.output;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx    = n_ctx + 2 * df.block;
    cp.n_batch  = cp.n_ubatch = std::max(n_batch, df.block);
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    df.ctx = llama_init_from_model(df.m, cp);
    if (!df.ctx) DIE("cannot create the DFlash context");
    llama_set_embeddings_nextn(df.ctx, true, false);
    llama_set_causal_attn(df.ctx, false);
    df.blk = common_batch(df.ctx);
    df.inj = common_batch(df.ctx);
    std::string ls;
    for (int l : df.layers) ls += " " + std::to_string(l);
    fprintf(stderr, "dflash: block %d, selector top-k %d, target layers%s, mask token %d\n", df.block, df.top_k, ls.c_str(), df.mask);
}

// best-first tree over a lattice: appends nodes to tok/par (par indexes tok; the root is at index root, which
// may be -1 for a root outside tok); nll (if set) gets each new node's path score, in nats
static void ddtree(const std::vector<float> & lat, int n_pos, int K, int root, int64_t pos0, int budget, float temp, bool noise,
                   std::vector<int32_t> & tok, std::vector<int> & par, std::vector<float> * nll = nullptr) {
    const int row = K + K * K;
    // log-probabilities of each position's candidates given each predecessor candidate
    std::vector<float> lp((size_t) n_pos * K * K);
    std::vector<float> s(K);
    for (int d = 0; d < n_pos; ++d) {
        const float * r = lat.data() + (size_t) d * row;
        for (int q = 0; q < (d == 0 ? 1 : K); ++q) {
            float mx = -INFINITY;
            for (int k = 0; k < K; ++k) {
                s[k] = r[K + q * K + k];
                if (noise && g_noise.T > 0) s[k] += g_noise.at(pos0 + 1 + d, (int64_t) r[k]);
                s[k] /= temp;
                mx = std::max(mx, s[k]);
            }
            double z = 0;
            for (int k = 0; k < K; ++k) z += exp((double) (s[k] - mx));
            const float lse = mx + (float) log(z);
            for (int k = 0; k < K; ++k) lp[((size_t) d * K + q) * K + k] = s[k] - lse;
        }
    }
    struct ent_t { float nll; int d, c, parent; bool operator>(const ent_t & o) const { return nll > o.nll; } };
    std::priority_queue<ent_t, std::vector<ent_t>, std::greater<>> heap;
    for (int k = 0; k < K; ++k) heap.push({-lp[k], 0, k, root});
    std::vector<int> cand_of;   // per new node, its candidate index
    const size_t base = tok.size();
    while (!heap.empty() && (int) (tok.size() - base) < budget) {
        const ent_t e = heap.top();
        heap.pop();
        const int32_t t = (int32_t) lat[(size_t) e.d * row + e.c];
        const int node = (int) tok.size();
        tok.push_back(t);
        par.push_back(e.parent);
        if (nll) nll->push_back(e.nll);
        if (e.d + 1 < n_pos) {
            for (int k = 0; k < K; ++k) heap.push({e.nll - lp[((size_t) (e.d + 1) * K + e.c) * K + k], e.d + 1, k, node});
        }
    }
}


// ---------------------------------------------------------------------------------------------
// DDTree mode of the engine (llama-specexec-hybrid and llama-specexec-server --dflash): each step's tree is a
// DDTree over the DFlash2 lattice anchored at the last committed token, verified by the streamed target

struct ddtree_opts_t {
    std::string path;       // --dflash
    int   budget = 128;     // --dd-budget: tree nodes below the root
    float temp   = 1.0f;    // --dd-temp
    bool  noise  = true;    // --dd-no-noise turns off ranking by the target's Gumbel noise (sampled requests)
};

static bool ddtree_arg(ddtree_opts_t & o, const std::string & s, const std::function<std::string()> & next) {
    if      (s == "--dflash")      o.path = next();
    else if (s == "--dd-budget")   o.budget = std::stoi(next());
    else if (s == "--dd-temp")     o.temp = std::stof(next());
    else if (s == "--dd-no-noise") o.noise = false;
    else return false;
    return true;
}

// before engine_t::load: opens the draft and sets the engine's arguments for DDTree mode
static void ddtree_prepare(engine_t & eng, args_t & a, dflash_t & df, const ddtree_opts_t & o) {
    if (!a.stream || !a.resident_head) DIE("--dflash needs --stream and --resident-head (the draft borrows the target's lm_head)");
    if (a.tree_survey || !a.dist_dump.empty() || a.spec_probe || !a.spec_dump.empty() || a.accept_ratio > 0 || a.kl_mode()) {
        DIE("--dflash: the research modes need the drafter's tree");
    }
    a.ddtree = true;
    a.budget = o.budget;
    a.depth  = 1;       // no draft levels: the verify carries the chain and the budget
    a.extra  = 0;
    a.pool   = 0;       // no draft states
    dflash_open(df, o.path, 0);
    eng.feat_layers = df.layers;
    // what dflash_init allocates: its K/V (full-size, f16, every layer: llama.cpp keeps a full SWA cache when
    // the context is reused) and a compute buffer, about the logits of one ubatch over the vocab
    const auto & hp = df.m->hparams;
    size_t kv = 0;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) kv += (size_t) (a.n_ctx + 2 * df.block) * (hp.n_embd_k_gqa(il) + hp.n_embd_v_gqa(il)) * 2;
    const size_t compute = (size_t) std::max(a.chunk, df.block) * llama_vocab_n_tokens(llama_model_get_vocab(df.m)) * sizeof(float) + (256u << 20);
    eng.extra_vram = kv + compute;
    fprintf(stderr, "dflash: reserving %.0f MiB for its context (K/V %.0f, compute %.0f)\n", eng.extra_vram / 1048576.0,
            kv / 1048576.0, compute / 1048576.0);
}

// after engine_t::load: the draft's context and the engine's hooks
static void ddtree_attach(engine_t & eng, dflash_t & df, const ddtree_opts_t & o) {
    size_t free0 = 0, free1 = 0, total = 0;
    ggml_backend_dev_memory(eng.gpu_dev, &free0, &total);
    df.E = eng.E;
    dflash_init(df, eng.target.m(), eng.args.n_ctx, eng.args.chunk);
    ggml_backend_dev_memory(eng.gpu_dev, &free1, &total);
    fprintf(stderr, "dflash: context took %.0f MiB of VRAM (reserved %.0f)\n", (double) (free0 - free1) / 1048576.0, eng.extra_vram / 1048576.0);
    eng.on_feat = [&eng, &df](const std::vector<int> & rows, int pos) {
        df.fbuf.resize(rows.size() * df.n_feat * df.E);
        for (size_t i = 0; i < rows.size(); ++i) {
            for (int k = 0; k < df.n_feat; ++k) eng.streamer->get_feat(df.fbuf.data() + (i * df.n_feat + k) * df.E, k, rows[i]);
        }
        df.inject(df.fbuf.data(), (int) rows.size(), pos);
    };
    // a resumed prompt keeps the features of its reused prefix: they were injected for the same tokens
    eng.on_start = [&df](int start) { llama_memory_seq_rm(llama_get_memory(df.ctx), 0, start, -1); };
    const int n_pos = df.block - 1;
    eng.dd_tree = [&df, o, n_pos](int pos, int32_t anchor, std::vector<int32_t> & tok, std::vector<int> & par) {
        df.draft(anchor, pos, df.lat);
        ddtree(df.lat, n_pos, df.top_k, -1, pos, o.budget, o.temp, o.noise, tok, par);
    };
    fprintf(stderr, "ddtree: budget %d, temp %.2f, noise %d\n", o.budget, o.temp, (int) o.noise);
}
