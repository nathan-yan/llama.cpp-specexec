// llama-specexec-ddtree: DDTree drafting verified by the engine's streamed target, for the comparison with
// standard speculative decoding (specexec-pytorch research/2026-12-06-prose-baseline-and-ddtree.md).
//
// A DFlash2 block-diffusion draft runs one forward per step over [anchor, mask x (block-1)] and returns its
// selector lattice: per block position the top-k candidates and, for each candidate of the previous position,
// the scores of the next position's candidates. DDTree grows a best-first tree of --dd-budget nodes over that
// lattice (a path scores the sum of its log-probabilities, each a softmax over the top-k at --dd-temp) and the
// target verifies the whole tree in one forward, with the target's layers streamed from host memory like
// specexec's (engine.h: streamer_t, tree-aware GatedDeltaNet). Acceptance is exact: the target's token at each
// node (argmax, or the Gumbel-max sample of engine.h's noise at --temp) is followed down the tree.
//
// The draft runs as a stock llama_context over the fork's DFlash2 graph. It has no embeddings or lm_head of its
// own; it borrows the target's (the target's lm_head must be in VRAM: --resident-head). The context features it
// is conditioned on are the inputs of the target layers it names, captured by the streamer during each verify
// (streamer_t::feat) and injected into its KV cache for the tokens the verify accepted.
//
// --dd-noise: in sampled mode the target's sample at position p is argmax over its kept set of l + T g(p, tok),
// with g known in advance. The tree then ranks a candidate by softmax((s + T g) / --dd-temp) instead of the
// draft's own softmax, which follows the sample the target will take. Lossless either way: g does not depend on
// the draft.

#include "dflash.h"

struct dd_args_t {
    std::string dflash;
    int   budget = 32;      // tree nodes below the root
    float temp   = 1.0f;    // softmax temperature over a position's candidates
    bool  noise  = false;   // rank by the target's Gumbel noise too (sampled mode)
    int   depth  = 0;       // cap on tree depth (0: the block)
    std::string tree_dump;  // per step: depth reached and tree size (JSON lines)
};

int main(int argc, char ** argv) {
    dd_args_t dd;
    args_t args = parse(argc, argv, [&](const std::string & s, const std::function<std::string()> & next) {
        if      (s == "--dflash")       dd.dflash = next();
        else if (s == "--dd-budget")    dd.budget = std::stoi(next());
        else if (s == "--dd-temp")      dd.temp = std::stof(next());
        else if (s == "--dd-noise")     dd.noise = true;
        else if (s == "--dd-depth")     dd.depth = std::stoi(next());
        else if (s == "--dd-dump")      dd.tree_dump = next();
        else return false;
        return true;
    });
    static bool log_all = args.log;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (log_all || level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);
    if (dd.dflash.empty() || args.bench.empty()) DIE("usage: %s -m target.gguf --dflash dflash2.gguf --bench prompts.jsonl --stream --resident-head ...", argv[0]);
    if (!args.stream || !args.resident_head) DIE("needs --stream and --resident-head (the draft borrows the target's lm_head)");
    llama_backend_init();
    ggml_backend_load_all();

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);

    net_t target;
    target.lm = load_model(args.target, true, false, true);
    target.hp = read_hparams(*target.lm);
    {
        ggml_backend_t backends[2] = { gpu, cpu };
        target.sched = ggml_backend_sched_new(backends, nullptr, 2, GRAPH_MAX, false, true);
    }
    const int E = target.hp.n_embd;
    const llama_vocab * vocab = llama_model_get_vocab(target.lm);

    // the draft, sharing the target's token embeddings (host) and lm_head (VRAM)
    dflash_t df;
    dflash_open(df, dd.dflash, E);
    dflash_init(df, target.m(), args.n_ctx, args.chunk);

    auto cache_type = [](const std::string & t) {
        if (t == "f16")  return GGML_TYPE_F16;
        if (t == "bf16") return GGML_TYPE_BF16;
        if (t == "q8_0") return GGML_TYPE_Q8_0;
        if (t == "q4_0") return GGML_TYPE_Q4_0;
        DIE("cache type: f16, bf16, q8_0 or q4_0");
    };
    memory_t mem;
    mem.init(target.hp, args.n_ctx, 4, GGML_TYPE_F16, cache_type(args.type_k), cache_type(args.type_v), ggml_backend_dev_buffer_type(gpu_dev));

    const int n_rows = dd.budget + df.block + 2;   // chain (accepted + bonus) and tree
    streamer_t st{target, mem};
    st.feat_layers = df.layers;
    if (args.temp > 0) {
        if (args.top_k <= 0) DIE("--temp needs --top-k (candidate sampling)");
        st.cand_max = args.top_k;
    }
    size_t budget = 0;
    if (args.resident < 0) {
        // what is free now, less a margin for the streamer's own buffers and compute
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(gpu_dev, &free, &total);
        const size_t margin = (size_t) args.resident_margin << 20;
        budget = free > margin ? free - margin : 0;
        fprintf(stderr, "resident auto: %.0f MiB free, %.0f margin\n", free / 1048576.0, margin / 1048576.0);
    }
    st.init(gpu_dev, args.slots, std::max(args.chunk, n_rows), args.resident, budget);
    target_t tgt{target, mem, &st, {}, {}};

    g_noise.top_k = args.temp > 0 ? args.top_k : 0;
    g_noise.top_p = args.top_p;
    g_noise.init(args.temp, args.seed, (int) target.m().output->ne[1]);

    std::unordered_set<int32_t> eos;
    for (int t = 0; t < llama_vocab_n_tokens(vocab); ++t) if (llama_vocab_is_eog(vocab, t)) eos.insert(t);

    FILE * tdump = dd.tree_dump.empty() ? nullptr : fopen(dd.tree_dump.c_str(), "w");
    const int n_pos = dd.depth > 0 ? std::min(dd.depth, df.block - 1) : df.block - 1;
    fprintf(stderr, "ddtree: budget %d, depth %d, temp %.2f, noise %d; sampling T %.2f top-k %d top-p %.2f seed %llu\n",
            dd.budget, n_pos, dd.temp, (int) dd.noise, args.temp, args.top_k, args.top_p, (unsigned long long) args.seed);

    std::ifstream f(args.bench);
    if (!f) DIE("cannot read %s", args.bench.c_str());
    std::string line;
    long tok_all = 0, steps_all = 0, acc_all = 0, rows_all = 0;
    double t_gen_all = 0, t_draft_all = 0, t_target_all = 0, t_inj_all = 0, sum_tps = 0;
    int n_prompts = 0;
    std::vector<float> lat, fv((size_t) df.n_feat * E);
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const nlohmann::json j = nlohmann::json::parse(line);
        const bool chat = j.value("chat", true);
        const std::string name = j.value("name", std::to_string(n_prompts));
        const std::vector<llama_token> prompt = tokenize(vocab, chat ? chat_text(j.at("prompt").get<std::string>()) : j.at("prompt").get<std::string>(), !chat);
        const int n_gen = j.value("n", args.n_gen);

        mem.clear_committed();
        llama_memory_clear(llama_get_memory(df.ctx), true);
        df.t_inject = df.t_draft = 0;

        // prefill in chunks like target_t::prefill, injecting each chunk's features
        int32_t first = -1;
        const int N = (int) prompt.size();
        for (int i0 = 0, n = 0; i0 < N; i0 += n) {
            n = std::min(args.chunk - i0 % args.chunk, N - i0);
            std::vector<int32_t> t(prompt.begin() + i0, prompt.begin() + i0 + n);
            std::vector<int> pr(n);
            for (int i = 0; i < n; ++i) pr[i] = i - 1;
            batch_t b = tree_batch(t, pr, i0, n - 1);
            b.rows = {n - 1};
            first = tgt.run(b).back();
            df.fbuf.resize((size_t) n * df.n_feat * E);
            for (int i = 0; i < n; ++i) for (int k = 0; k < df.n_feat; ++k) st.get_feat(df.fbuf.data() + ((size_t) i * df.n_feat + k) * E, k, i);
            df.inject(df.fbuf.data(), n, i0);
        }

        const double t1 = now_s();
        int prefix_len = N;
        std::vector<int32_t> chain = {first}, out = {first};
        int steps = 0;
        long accepted = 0, tree_rows = 0;
        double t_draft = 0, t_target = 0;
        while ((int) out.size() < n_gen && !eos.count(out.back())) {
            if (prefix_len + (int) chain.size() + n_rows + 2 > mem.n_ctx) break;
            const double a = now_s();
            const int root = (int) chain.size() - 1;
            const int64_t pos0 = prefix_len + root;
            df.draft(chain.back(), (int) pos0, lat);
            std::vector<int32_t> tt = chain;
            std::vector<int> tp(chain.size());
            for (size_t i = 0; i < chain.size(); ++i) tp[i] = (int) i - 1;
            ddtree(lat, n_pos, df.top_k, root, pos0, dd.budget, dd.temp, dd.noise, tt, tp);
            const double b = now_s();

            // verify (target_t::verify, keeping each node's batch row for its features)
            std::vector<int> order, npar;
            dfs_order(tp, order, npar);
            std::vector<int32_t> vt(order.size());
            for (size_t k = 0; k < order.size(); ++k) vt[k] = tt[order[k]];
            batch_t vb = tree_batch(vt, npar, prefix_len, root);
            for (int k = root; k < (int) vt.size(); ++k) vb.rows.push_back(k);
            const std::vector<int32_t> am = tgt.run(vb);
            std::vector<int32_t> next(tt.size(), -1);
            std::vector<int> row_of(tt.size(), -1);
            for (int k = 0; k < (int) vt.size(); ++k) row_of[order[k]] = k;
            for (int k = root; k < (int) vt.size(); ++k) next[order[k]] = am[k - root];
            std::vector<int> path;
            int32_t bonus;
            accepted_path(tt, tp, next, root, path, bonus);
            const double c = now_s();

            // features of the anchor and the accepted nodes, at positions pos0..
            {
                std::vector<int> on = {root};
                on.insert(on.end(), path.begin(), path.end());
                df.fbuf.resize(on.size() * df.n_feat * E);
                for (size_t i = 0; i < on.size(); ++i) {
                    for (int k = 0; k < df.n_feat; ++k) st.get_feat(df.fbuf.data() + (i * df.n_feat + k) * E, k, row_of[on[i]]);
                }
                df.inject(df.fbuf.data(), (int) on.size(), (int) pos0);
            }
            if (tdump) {
                fprintf(tdump, "{\"name\":\"%s\",\"step\":%d,\"acc\":%zu,\"rows\":%zu}\n", name.c_str(), steps, path.size(), tt.size() - chain.size());
            }
            prefix_len += (int) chain.size();
            const size_t rows = tt.size() - chain.size();
            chain.clear();
            for (int i : path) chain.push_back(tt[i]);
            chain.push_back(bonus);
            for (size_t i = 0; i < chain.size(); ++i) if (eos.count(chain[i])) { chain.resize(i + 1); break; }
            out.insert(out.end(), chain.begin(), chain.end());
            steps++;
            accepted += (long) path.size();
            tree_rows += (long) rows;
            t_draft += b - a;
            t_target += now_s() - b;
            (void) c;
        }
        const double t_gen = now_s() - t1;
        if ((int) out.size() > n_gen) out.resize(n_gen);
        uint64_t hash = 0;
        for (int32_t t : out) hash = mix64(hash ^ (uint64_t) (uint32_t) t);
        const double tps = out.size() / t_gen;
        printf("bench %-16s %4d prompt, %4zu tok in %6.2f s: %6.2f tok/s, %3d steps, %5.2f acc/step, draft %4.0f ms, target %4.0f ms, rows %.1f, out %016llx\n",
               name.c_str(), N, out.size(), t_gen, tps, steps, steps ? (double) accepted / steps : 0.0,
               steps ? t_draft / steps * 1e3 : 0.0, steps ? t_target / steps * 1e3 : 0.0, steps ? (double) tree_rows / steps : 0.0,
               (unsigned long long) hash);
        fflush(stdout);
        tok_all += (long) out.size(); steps_all += steps; acc_all += accepted; rows_all += tree_rows;
        t_gen_all += t_gen; t_draft_all += t_draft; t_target_all += t_target; t_inj_all += df.t_inject; sum_tps += tps; ++n_prompts;
    }
    printf("bench total: %d prompts, %ld tokens in %.1f s: %.2f tok/s (mean of prompts %.2f); %.2f acc/step over %ld steps; "
           "per step draft %.1f ms, target %.1f ms (of which injection %.1f ms); %.1f tree rows/step\n",
           n_prompts, tok_all, t_gen_all, tok_all / t_gen_all, n_prompts ? sum_tps / n_prompts : 0.0,
           steps_all ? (double) acc_all / steps_all : 0.0, steps_all, steps_all ? t_draft_all / steps_all * 1e3 : 0.0,
           steps_all ? t_target_all / steps_all * 1e3 : 0.0, steps_all ? t_inj_all / steps_all * 1e3 : 0.0,
           steps_all ? (double) rows_all / steps_all : 0.0);
    if (tdump) fclose(tdump);
    return 0;
}
