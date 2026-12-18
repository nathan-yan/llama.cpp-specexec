// llama-specexec-hybrid: the engine (engine.h) from the command line. One prompt (-p / -f), or a
// JSONL benchmark (--bench), plus the research modes: --kl-base, --kl-text, --check-serial, --check-greedy,
// --tree-survey, --accept-ratio, --dist-dump.
//
// --dflash: DDTree mode (dflash.h), a DFlash2 draft's DDTree in place of the drafter (--dd-budget, --dd-temp,
// --dd-no-noise), for the same benchmarks and request settings as specexec.

#include "dflash.h"

// the target's own greedy decoding with stock llama.cpp (llama_context, llama_decode)
static std::vector<llama_token> stock_greedy(llama_model * model, const std::vector<llama_token> & prompt, int n_gen, int n_ctx,
                                             std::vector<float> & gap, const std::string & lora_path, float lora_scale) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cp);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_adapter_lora * adapter = nullptr;
    if (!lora_path.empty()) {
        adapter = llama_adapter_lora_init(model, lora_path.c_str());
        if (!adapter) DIE("stock: cannot load %s", lora_path.c_str());
        llama_set_adapters_lora(ctx, &adapter, 1, &lora_scale);
    }
    std::vector<llama_token> out;
    std::vector<llama_token> toks = prompt;
    llama_batch batch = llama_batch_get_one(toks.data(), (int) toks.size());
    for (int i = 0; i < n_gen; ++i) {
        if (llama_decode(ctx, batch)) DIE("llama_decode failed");
        const float * logits = llama_get_logits_ith(ctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        llama_token best = (llama_token) (std::max_element(logits, logits + nv) - logits);
        float second = -INFINITY;
        for (int j = 0; j < nv; ++j) if (j != best) second = std::max(second, logits[j]);
        gap.push_back(logits[best] - second);
        out.push_back(best);
        if (llama_vocab_is_eog(vocab, best)) break;
        toks = {best};
        batch = llama_batch_get_one(toks.data(), 1);
    }
    llama_free(ctx);
    if (adapter) llama_adapter_lora_free(adapter);
    return out;
}

// llama-perplexity --kl-divergence on this engine's streamed target: same file, same chunks
// (BOS first when the vocab adds one), same rows (n_ctx/2 .. n_ctx-2) and the same math, so a
// target stock llama.cpp cannot run (--residual) is scored like one it can
static void kl_eval(target_t & tgt, streamer_t & st, memory_t & mem, const llama_vocab * vocab, const std::string & path, int max_chunks, const std::string & dump) {
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    in.read(magic, 8);
    if (!in || memcmp(magic, "_logits_", 8) != 0) DIE("%s is not a llama-perplexity logits file", path.c_str());
    uint32_t n_ctx;
    int n_vocab, n_chunk;
    in.read((char *) &n_ctx, 4);
    in.read((char *) &n_vocab, 4);
    in.read((char *) &n_chunk, 4);
    if (n_vocab != llama_vocab_n_tokens(vocab)) DIE("vocab %d in the file, %d in the model", n_vocab, llama_vocab_n_tokens(vocab));
    const int V = (int) ggml_nelements(st.lg0);
    if (V < n_vocab) DIE("lm_head has %d rows for %d tokens", V, n_vocab);
    std::vector<int32_t> tokens((size_t) n_ctx * n_chunk);
    in.read((char *) tokens.data(), tokens.size() * sizeof(int32_t));
    if (!in) DIE("cannot read the tokens of %s", path.c_str());
    const int first = n_ctx / 2, nr = n_ctx - 1 - first, nv = 2 * ((n_vocab + 1) / 2) + 4;
    if (nr > st.n_full) DIE("n_ctx %u needs %d full-logit rows, the streamer has %d", n_ctx, nr, st.n_full);
    if ((int) n_ctx > mem.n_ctx) DIE("n_ctx %u in the file, -c %d", n_ctx, mem.n_ctx);
    if (max_chunks > 0) n_chunk = std::min(n_chunk, max_chunks);

    struct acc_t { double nll = 0, nll2 = 0, nllb = 0, nllb2 = 0, nn = 0, kld = 0, kld2 = 0, pd2 = 0, pd4 = 0; long same = 0, n = 0; } tot;
    std::vector<uint16_t> base((size_t) nr * nv);
    std::vector<float> lg((size_t) nr * V);
    std::vector<float> kls;                       // every row's KL, for the percentiles llama-perplexity prints
    std::vector<float> nlls;                      // every row's (target NLL, base NLL) of the text's next token
    kls.reserve((size_t) n_chunk * nr);
    const int n_thr = std::max(1u, std::thread::hardware_concurrency());
    const double t0 = now_s();
    for (int ci = 0; ci < n_chunk; ++ci) {
        in.read((char *) base.data(), base.size() * sizeof(uint16_t));
        if (!in) DIE("cannot read chunk %d's log-probs", ci);
        std::vector<int32_t> tok(tokens.begin() + (size_t) ci * n_ctx, tokens.begin() + (size_t) (ci + 1) * n_ctx);
        if (llama_vocab_get_add_bos(vocab)) tok[0] = llama_vocab_bos(vocab);
        std::vector<int> parent(n_ctx);
        for (int i = 0; i < (int) n_ctx; ++i) parent[i] = i - 1;
        mem.clear_committed();
        batch_t b = tree_batch(tok, parent, 0, n_ctx - 1);
        b.rows.clear();
        for (int r = first; r < (int) n_ctx - 1; ++r) b.rows.push_back(r);
        tgt.run(b);
        st.get_full(lg, lg.size() / ggml_nelements(st.lg0));

        std::vector<acc_t> part(n_thr);
        std::vector<float> ckl(nr), cnll(2 * (size_t) nr);
        std::vector<std::thread> th;
        for (int t = 0; t < n_thr; ++t) th.emplace_back([&, t] {
            acc_t & a = part[t];
            for (int r = t; r < nr; r += n_thr) {
                const float * l = lg.data() + (size_t) r * V;
                const int target_tok = tokens[(size_t) ci * n_ctx + first + r + 1];
                float mx = l[0]; int imax = 0;
                for (int i = 1; i < n_vocab; ++i) if (l[i] > mx) { mx = l[i]; imax = i; }
                double se = 0;
                for (int i = 0; i < n_vocab; ++i) se += expf(l[i] - mx);
                const float lse = log(se);
                const uint16_t * bp = base.data() + (size_t) r * nv;
                const float scale = ((const float *) bp)[0], minlp = ((const float *) bp)[1];
                bp += 4;
                const float nll = mx + lse - l[target_tok];
                const float nllb = -(scale * bp[target_tok] + minlp);
                a.nll += nll; a.nll2 += nll * nll; a.nllb += nllb; a.nllb2 += nllb * nllb; a.nn += nll * nllb;
                const float mlse = mx + lse;
                double kl = 0; int imaxb = -1; float pbmax = 0;
                for (int i = 0; i < n_vocab; ++i) {
                    const float lpb = scale * bp[i] + minlp;
                    if (i == 0 || lpb > pbmax) { pbmax = lpb; imaxb = i; }
                    if (lpb > -16.f) kl += expf(lpb) * (lpb - l[i] + mlse);
                }
                a.kld += kl; a.kld2 += kl * kl; ckl[r] = (float) kl; cnll[2 * r] = nll; cnll[2 * r + 1] = nllb;
                const double pd = expf(-nll) - expf(-nllb);
                a.pd2 += pd * pd; a.pd4 += pd * pd * pd * pd;
                a.same += imax == imaxb; a.n++;
            }
        });
        for (auto & t : th) t.join();
        kls.insert(kls.end(), ckl.begin(), ckl.end());
        nlls.insert(nlls.end(), cnll.begin(), cnll.end());
        for (const auto & a : part) {
            tot.nll += a.nll; tot.nll2 += a.nll2; tot.nllb += a.nllb; tot.nllb2 += a.nllb2; tot.nn += a.nn;
            tot.kld += a.kld; tot.kld2 += a.kld2; tot.pd2 += a.pd2; tot.pd4 += a.pd4; tot.same += a.same; tot.n += a.n;
        }
        const double n = tot.n;
        auto unc = [n](double s, double s2) { const double m = s / n, v = s2 / n - m * m; return v > 0 && n > 10 ? sqrt(v / (n - 1)) : 0.0; };
        const double lp = tot.nll / n, lpb = tot.nllb / n;
        const double cov = (tot.nn / n - lp * lpb) / (n - 1);
        const double rat_unc = sqrt(pow(unc(tot.nll, tot.nll2), 2) + pow(unc(tot.nllb, tot.nllb2), 2) - 2 * cov);
        const double top = tot.same / n;
        fprintf(stderr, "%4d  PPL %.4f (base %.4f)  ln ratio %.5f ± %.5f  KLD %.5f ± %.5f  Δp RMS %.3f%%  same top %.3f ± %.3f%%  (%.1f s/chunk)\n",
                ci + 1, exp(lp), exp(lpb), lp - lpb, rat_unc, tot.kld / n, unc(tot.kld, tot.kld2),
                100 * sqrt(tot.pd2 / n), 100 * top, 100 * sqrt(top * (1 - top) / (n - 1)), (now_s() - t0) / (ci + 1));
    }
    if (!dump.empty()) {
        FILE * f = fopen(dump.c_str(), "wb");
        if (!f || fwrite(kls.data(), sizeof(float), kls.size(), f) != kls.size()) DIE("cannot write %s", dump.c_str());
        fclose(f);
        const std::string dn = dump + ".nll";     // float32 pairs (target, base) per row
        f = fopen(dn.c_str(), "wb");
        if (!f || fwrite(nlls.data(), sizeof(float), nlls.size(), f) != nlls.size()) DIE("cannot write %s", dn.c_str());
        fclose(f);
    }
    if (kls.empty()) return;
    std::vector<float> s = kls;
    std::sort(s.begin(), s.end());
    // llama-perplexity's percentile: linear between the two nearest ranks
    auto pct = [&s](double p) { const double x = p * (s.size() - 1); const size_t i = (size_t) x; const double fr = x - i;
                                return i + 1 < s.size() ? s[i] * (1 - fr) + s[i + 1] * fr : (double) s[i]; };
    fprintf(stderr, "KLD over %zu tokens: mean %.6f  median %.6f  90%% %.6f  95%% %.6f  99%% %.6f  99.9%% %.6f  max %.6f\n",
            s.size(), tot.kld / tot.n, pct(0.5), pct(0.9), pct(0.95), pct(0.99), pct(0.999), (double) s.back());
}

// --kl-text: the target against another run of itself (another KV cache type, say) at the end of long
// contexts. The text is cut into -c token chunks; each is prefilled from empty in --chunk batches like a
// served prompt, then its last --kl-rows tokens run as one batch whose full logits are kept (a whole
// long chunk's logits would not fit). --kl-write stores those rows' log-probs as f16; --kl-ref scores
// this run against such a file: KL(ref || this), top-1 agreement, and both runs' NLL of the text
static void kl_text_eval(target_t & tgt, streamer_t & st, memory_t & mem, const llama_vocab * vocab, const args_t & args) {
    if (args.kl_write.empty() == args.kl_ref.empty()) DIE("--kl-text needs one of --kl-write or --kl-ref");
    std::ifstream tf(args.kl_text);
    if (!tf) DIE("cannot read %s", args.kl_text.c_str());
    const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    const std::vector<llama_token> all = tokenize(vocab, text, true);
    const int n_ctx = mem.n_ctx, R = args.kl_rows, nv = llama_vocab_n_tokens(vocab), V = (int) ggml_nelements(st.lg0);
    if (R < 2 || R >= n_ctx) DIE("--kl-rows %d for -c %d", R, n_ctx);
    int n_chunk = (int) (all.size() / n_ctx);
    if (args.kl_chunks > 0) n_chunk = std::min(n_chunk, args.kl_chunks);
    if (n_chunk == 0) DIE("%s has %zu tokens, fewer than -c %d", args.kl_text.c_str(), all.size(), n_ctx);
    fprintf(stderr, "kl-text: %zu tokens, %d chunks of %d, last %d rows of each scored\n", all.size(), n_chunk, n_ctx, R);
    const int nr = R - 1;  // rows whose next token is inside the chunk
    std::FILE * out = nullptr;
    std::ifstream ref;
    if (!args.kl_write.empty()) {
        out = std::fopen(args.kl_write.c_str(), "wb");
        if (!out) DIE("cannot write %s", args.kl_write.c_str());
        const int32_t hdr[4] = {n_ctx, R, nv, n_chunk};
        std::fwrite("KVKL0001", 1, 8, out);
        std::fwrite(hdr, 4, 4, out);
    } else {
        ref.open(args.kl_ref, std::ios::binary);
        char magic[8];
        int32_t hdr[4];
        ref.read(magic, 8);
        ref.read((char *) hdr, 16);
        if (!ref || memcmp(magic, "KVKL0001", 8) != 0) DIE("%s is not a --kl-write file", args.kl_ref.c_str());
        if (hdr[0] != n_ctx || hdr[1] != R || hdr[2] != nv) DIE("%s: -c %d, rows %d, vocab %d; this run %d, %d, %d",
                                                                args.kl_ref.c_str(), hdr[0], hdr[1], hdr[2], n_ctx, R, nv);
        n_chunk = std::min(n_chunk, (int) hdr[3]);
    }
    std::vector<float> lg((size_t) R * V);
    std::vector<ggml_fp16_t> lp16((size_t) nr * nv), ref16((size_t) nr * nv);
    std::vector<int32_t> rtok(n_ctx);
    double kl = 0, kl2 = 0, nll = 0, nll_ref = 0;
    long same = 0, n = 0;
    const int n_thr = std::max(1u, std::thread::hardware_concurrency());
    const double t0 = now_s();
    for (int ci = 0; ci < n_chunk; ++ci) {
        std::vector<int32_t> tok(all.begin() + (size_t) ci * n_ctx, all.begin() + (size_t) (ci + 1) * n_ctx);
        if (llama_vocab_get_add_bos(vocab)) tok[0] = llama_vocab_bos(vocab);
        mem.clear_committed();
        tgt.prefill(std::vector<int32_t>(tok.begin(), tok.end() - R), 0, args.chunk);
        std::vector<int32_t> tail(tok.end() - R, tok.end());
        std::vector<int> parent(R);
        for (int i = 0; i < R; ++i) parent[i] = i - 1;
        batch_t b = tree_batch(tail, parent, n_ctx - R, R - 1);
        b.rows.clear();
        for (int r = 0; r < R; ++r) b.rows.push_back(r);
        tgt.run(b);
        st.get_full(lg, lg.size() / ggml_nelements(st.lg0));
        if (out) {
            std::fwrite(tok.data(), 4, n_ctx, out);
        } else {
            ref.read((char *) rtok.data(), (size_t) n_ctx * 4);
            ref.read((char *) ref16.data(), ref16.size() * sizeof(ggml_fp16_t));
            if (!ref) DIE("cannot read chunk %d of %s", ci, args.kl_ref.c_str());
            if (rtok != tok) DIE("chunk %d: tokens differ from %s (another text or tokenizer?)", ci, args.kl_ref.c_str());
        }
        std::vector<double> pk(n_thr), pk2(n_thr), pn(n_thr), pnr(n_thr);
        std::vector<long> ps(n_thr);
        std::vector<std::thread> th;
        for (int t = 0; t < n_thr; ++t) th.emplace_back([&, t] {
            for (int r = t; r < nr; r += n_thr) {
                const float * l = lg.data() + (size_t) r * V;
                float mx = l[0];
                int imax = 0;
                for (int i = 1; i < nv; ++i) if (l[i] > mx) { mx = l[i]; imax = i; }
                double se = 0;
                for (int i = 0; i < nv; ++i) se += exp(l[i] - mx);
                const float mlse = mx + (float) log(se);
                ggml_fp16_t * w = lp16.data() + (size_t) r * nv;
                for (int i = 0; i < nv; ++i) w[i] = ggml_fp32_to_fp16(l[i] - mlse);
                const int next = tail[r + 1];
                pn[t] += mlse - l[next];
                if (out) continue;
                const ggml_fp16_t * q = ref16.data() + (size_t) r * nv;
                double k = 0;
                float bmax = -INFINITY;
                int bi = 0;
                for (int i = 0; i < nv; ++i) {
                    const float lr = ggml_fp16_to_fp32(q[i]);
                    if (lr > bmax) { bmax = lr; bi = i; }
                    if (lr > -20.f) k += exp(lr) * (lr - (l[i] - mlse));
                }
                pk[t] += k; pk2[t] += k * k; pnr[t] -= ggml_fp16_to_fp32(q[next]);
                ps[t] += bi == imax;
            }
        });
        for (auto & x : th) x.join();
        if (out) std::fwrite(lp16.data(), sizeof(ggml_fp16_t), lp16.size(), out);
        for (int t = 0; t < n_thr; ++t) { kl += pk[t]; kl2 += pk2[t]; nll += pn[t]; nll_ref += pnr[t]; same += ps[t]; }
        n += nr;
        if (out) {
            fprintf(stderr, "%4d  NLL %.4f  (%.1f s/chunk)\n", ci + 1, nll / n, (now_s() - t0) / (ci + 1));
        } else {
            const double m = kl / n, sd = sqrt(std::max(0.0, kl2 / n - m * m) / std::max(1L, n - 1));
            fprintf(stderr, "%4d  KLD %.5f ± %.5f  same top %.3f%%  NLL %.4f (ref %.4f)  (%.1f s/chunk)\n", ci + 1, m, sd,
                    100.0 * same / n, nll / n, nll_ref / n, (now_s() - t0) / (ci + 1));
        }
    }
    if (out) std::fclose(out);
}

int main(int argc, char ** argv) {
    ddtree_opts_t dd;
    args_t args = parse(argc, argv, [&](const std::string & s, const std::function<std::string()> & next) { return ddtree_arg(dd, s, next); });
    static bool log_all = args.log;
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (log_all || level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
    }, nullptr);
    llama_backend_init();
    ggml_backend_load_all();

    engine_t eng;
    dflash_t df;
    if (!dd.path.empty()) ddtree_prepare(eng, args, df, dd);
    eng.load(args);
    if (!dd.path.empty()) ddtree_attach(eng, df, dd);
    const llama_vocab * vocab = eng.vocab;
    std::vector<llama_token> prompt = tokenize(vocab, args.chat ? chat_text(args.prompt) : args.prompt, !args.chat);
    if (args.bench.empty()) fprintf(stderr, "prompt: %zu tokens\n", prompt.size());
    if (!args.kl_base.empty()) {
        kl_eval(*eng.tgt, *eng.streamer, eng.mem, vocab, args.kl_base, args.kl_chunks, args.kl_dump);
        return 0;
    }
    if (!args.kl_text.empty()) {
        kl_text_eval(*eng.tgt, *eng.streamer, eng.mem, vocab, args);
        return 0;
    }
    const gen_params gp = eng.defaults;
    const std::string err = eng.check(gp);
    if (!err.empty()) DIE("%s", err.c_str());

    if (!args.bench.empty()) {
        // one line per prompt, then totals: tok/s over all tokens, per-step means over all steps
        std::ifstream f(args.bench);
        if (!f) DIE("cannot read %s", args.bench.c_str());
        std::string line;
        long tok = 0, steps = 0, acc = 0, fwd = 0, n_exp = 0, n_agr = 0, guess = 0, guess_top1 = 0, orphans = 0;
        double t_gen = 0, t_draft = 0, t_target = 0, t_fwd = 0, sum_tps = 0;
        long guess2 = 0, guess2_hit = 0, lvl_fwd = 0, lvl_nodes = 0;
        long ext = 0, ext_mtp = 0, ext_acc = 0, vrows = 0, spec_steps = 0, spec_hit[6] = {}, adapt = 0;
        int n = 0;
        FILE * q_out = args.q_dump.empty() ? nullptr : fopen(args.q_dump.c_str(), "w");
        if (!args.q_dump.empty() && !q_out) DIE("cannot write %s", args.q_dump.c_str());
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            const nlohmann::json j = nlohmann::json::parse(line);
            const bool chat = j.value("chat", true);
            const std::string name = j.value("name", std::to_string(n));
            std::vector<llama_token> pr = tokenize(vocab, chat ? chat_text(j.at("prompt").get<std::string>()) : j.at("prompt").get<std::string>(), !chat);
            eng.dist_name = name;
            // a line may override the request settings, as a server request would
            gen_params lp = gp;
            lp.n_gen          = j.value("n", lp.n_gen);
            lp.temp           = j.value("temp", lp.temp);
            lp.top_k          = j.value("top_k", lp.top_k);
            lp.top_p          = j.value("top_p", lp.top_p);
            lp.seed           = j.value("seed", lp.seed);
            lp.draft_temp     = j.value("draft_temp", lp.draft_temp);
            lp.min_gain       = j.value("min_gain", lp.min_gain);
            const std::string lerr = eng.check(lp);
            if (!lerr.empty()) DIE("bench %s: %s", name.c_str(), lerr.c_str());
            const gen_t g = eng.generate(pr, lp);
            if (q_out) {
                const nlohmann::json rec = {{"name", name}, {"prompt", pr}, {"output", g.out}, {"q", g.qs}};
                fprintf(q_out, "%s\n", rec.dump().c_str());
                fflush(q_out);
            }
            uint64_t hash = 0;
            for (int32_t t : g.out) hash = mix64(hash ^ (uint64_t) (uint32_t) t);
            if (g_dist) {
                nlohmann::json pieces = nlohmann::json::array();
                for (int32_t t : g.out) pieces.push_back(piece(vocab, t));
                const nlohmann::json rec = {{"name", name}, {"output", g.out}, {"pieces", pieces}};
                fprintf(g_dist, "%s\n", rec.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace).c_str());
                fflush(g_dist);
            }
            const double tps = g.out.size() / g.t_gen;
            printf("bench %-16s %4zu prompt, %4zu tok in %6.2f s: %6.2f tok/s, %3d steps, %5.2f acc/step, draft %4.0f ms, target %4.0f ms, agree %.3f, rows %.1f, out %016llx\n",
                   name.c_str(), pr.size(), g.out.size(), g.t_gen, tps, g.steps, g.steps ? (double) g.accepted / g.steps : 0.0,
                   g.steps ? g.t_draft / g.steps * 1e3 : 0.0, g.steps ? g.t_target / g.steps * 1e3 : 0.0,
                   g.n_expanded ? (double) g.n_agree / g.n_expanded : 0.0, g.steps ? (double) eng.drf->n_rows / g.steps : 0.0,
                   (unsigned long long) hash);
            fflush(stdout);
            tok += (long) g.out.size(); steps += g.steps; acc += g.accepted; t_gen += g.t_gen; t_draft += g.t_draft; t_target += g.t_target;
            fwd += eng.drf->tm.calls; t_fwd += eng.drf->tm.build + eng.drf->tm.alloc + eng.drf->tm.compute; n_exp += g.n_expanded; n_agr += g.n_agree;
            guess += eng.drf->n_guess; guess_top1 += eng.drf->n_guess_top1; orphans += eng.drf->n_orphan_pops; sum_tps += tps; ++n;
            guess2 += eng.drf->n_guess2; guess2_hit += eng.drf->n_guess2_hit; lvl_fwd += eng.drf->n_level_fwd; lvl_nodes += eng.drf->n_level_nodes;
            ext += eng.drf->n_extra; ext_mtp += eng.drf->n_extra_mtp; ext_acc += g.n_extra_acc; vrows += eng.drf->n_rows;
            spec_steps += eng.drf->n_spec_steps;
            adapt += g.n_adapt;
            if (args.adapt_temp > 0) printf("adapt %s %ld/%d\n", name.c_str(), g.n_adapt, g.steps);
            for (int j = 0; j < 6; ++j) spec_hit[j] += eng.drf->n_spec_hit[j];
        }
        printf("bench extra: %.1f verify rows/step; %.1f extra leaves/step (%.1f MTP guesses), %.3f accepted/step from them\n",
               steps ? (double) vrows / steps : 0.0, steps ? (double) ext / steps : 0.0, steps ? (double) ext_mtp / steps : 0.0,
               steps ? (double) ext_acc / steps : 0.0);
        if (adapt) printf("bench adapt: %ld of %ld steps at the adapted temperature\n", adapt, steps);
        if (spec_steps) {
            printf("bench spec: reached (node, bonus) in the top 1/2/4/8/16/64 candidates at %.3f %.3f %.3f %.3f %.3f %.3f of %ld steps\n",
                   (double) spec_hit[0] / spec_steps, (double) spec_hit[1] / spec_steps, (double) spec_hit[2] / spec_steps,
                   (double) spec_hit[3] / spec_steps, (double) spec_hit[4] / spec_steps, (double) spec_hit[5] / spec_steps, spec_steps);
        }
        printf("bench mtp: second guesses %ld run, %ld in the first guess's top-k; %.2f nodes per level forward, %.2f padding rows\n",
               guess2, guess2_hit, lvl_fwd ? (double) lvl_nodes / lvl_fwd : 0.0, g_n_level ? (double) g_n_dummy / g_n_level : 0.0);
        printf("bench total: %d prompts, %ld tokens in %.1f s: %.2f tok/s (mean of prompts %.2f); %.2f acc/step over %ld steps; "
               "per step draft %.1f ms (%.2f forwards of %.1f ms), target %.1f ms; agree %.4f; mtp guesses = top-1 %.3f; orphaned pops/step %.2f\n",
               n, tok, t_gen, tok / t_gen, n ? sum_tps / n : 0.0, steps ? (double) acc / steps : 0.0, steps,
               steps ? t_draft / steps * 1e3 : 0.0, steps ? (double) fwd / steps : 0.0, fwd ? t_fwd / fwd * 1e3 : 0.0,
               steps ? t_target / steps * 1e3 : 0.0, n_exp ? (double) n_agr / n_exp : 0.0, guess ? (double) guess_top1 / guess : 0.0, steps ? (double) orphans / steps : 0.0);
        if (args.tree_survey) {
            printf("survey expected accepted/step %.3f (sum of predicted reach), actual %.3f; clean stops %ld, mean predicted reach at the stop %.3f\n",
                   eng.sv.steps ? eng.sv.expected / eng.sv.steps : 0.0, eng.sv.steps ? (double) eng.sv.actual / eng.sv.steps : 0.0, eng.sv.clean, eng.sv.clean ? eng.sv.clean_q / eng.sv.clean : 0.0);
            static const char * why[4] = {"depth", "min_gain", "budget", "drained"};
            for (int r = 0; r < 4; ++r) printf("survey end %-8s clean %ld, after a draft error %ld\n", why[r], eng.sv.end[r][1], eng.sv.end[r][0]);
            for (int k = 0; k < survey_t::B; ++k) {
                printf("survey reach [%.2f,%.2f) nodes %ld predicted %.4f actual %.4f\n", survey_t::edge[k], survey_t::edge[k + 1], eng.sv.reach_n[k],
                       eng.sv.reach_n[k] ? eng.sv.reach_q[k] / eng.sv.reach_n[k] : 0.0, eng.sv.reach_n[k] ? (double) eng.sv.reach_hit[k] / eng.sv.reach_n[k] : 0.0);
            }
            for (int a = 0; a < 2; ++a) for (int k = 0; k < survey_t::B; ++k) {
                printf("survey top1 %s [%.2f,%.2f) nodes %ld confidence %.4f accuracy %.4f\n", a ? "reached" : "all", survey_t::edge[k], survey_t::edge[k + 1],
                       eng.sv.conf_n[a][k], eng.sv.conf_n[a][k] ? eng.sv.conf_q[a][k] / eng.sv.conf_n[a][k] : 0.0, eng.sv.conf_n[a][k] ? (double) eng.sv.conf_hit[a][k] / eng.sv.conf_n[a][k] : 0.0);
            }
        }
        if (args.accept_ratio > 0) {
            printf("bench ties: ratio %.3f; stops at a leaf %ld; misses by best child / greedy:", args.accept_ratio, eng.near.leaf);
            for (int i = 0; i < near_t::B; ++i) printf(" >=%.2f:%ld", near_t::edge[i], eng.near.miss[i]);
            printf("; relaxed accepts %ld (%.2f per 100 tokens, mean %.4f nats)\n", eng.near.relaxed, tok ? 100.0 * eng.near.relaxed / tok : 0.0,
                   eng.near.relaxed ? eng.near.relaxed_nats / eng.near.relaxed : 0.0);
            printf("bench evaluated-no-child: on top-1 path: draft right %ld, wrong %ld; off top-1 path: draft right %ld, wrong %ld\n",
                   eng.near.eval[0][1], eng.near.eval[0][0], eng.near.eval[1][1], eng.near.eval[1][0]);
            printf("bench leaves: root %ld, evaluated-no-child %ld, main top-1 path %ld (mean len %.1f; <8:%ld 8-15:%ld 16-31:%ld >=32:%ld), "
                   "last edge off top-1 %ld, earlier edge off top-1 %ld (off-path mean len %.1f)\n",
                   eng.near.leaf_root, eng.near.leaf_evaluated, eng.near.leaf_main, eng.near.leaf_main ? (double) eng.near.main_len_sum / eng.near.leaf_main : 0.0,
                   eng.near.main_len[0], eng.near.main_len[1], eng.near.main_len[2], eng.near.main_len[3], eng.near.leaf_last_off, eng.near.leaf_earlier_off,
                   eng.near.leaf_last_off + eng.near.leaf_earlier_off ? (double) eng.near.off_len_sum / (eng.near.leaf_last_off + eng.near.leaf_earlier_off) : 0.0);
        }
        return 0;
    }

    const gen_t gr = eng.generate(prompt, gp);
    const std::vector<int32_t> & out = gr.out;
    const int steps = gr.steps;
    std::string generated;
    for (int32_t t : out) generated += piece(vocab, t);
    printf("%s\n", generated.c_str());

    fprintf(stderr, "\nprefill %.2f s (%zu tokens)\n", gr.t_prefill, prompt.size());
    fprintf(stderr, "generated %zu tokens in %.2f s: %.2f tok/s, %d steps, %.2f tokens/step (%.2f accepted)\n",
            out.size(), gr.t_gen, out.size() / gr.t_gen, steps, steps ? (double) (out.size() - 1) / steps : 0.0,
            steps ? (double) gr.accepted / steps : 0.0);
    fprintf(stderr, "drafting stopped early (expected gain < %.2f) at %ld of %d steps\n", args.min_gain, eng.drf->n_early_stops, steps);
    if (args.mtp) {
        fprintf(stderr, "mtp: %ld guesses run, %ld its parent's top-1, %ld in its top-%d; %.2f nodes expanded per level forward (%ld forwards)\n",
                eng.drf->n_guess, eng.drf->n_guess_top1, eng.drf->n_guess_hit, args.topk,
                eng.drf->n_level_fwd ? (double) eng.drf->n_level_nodes / eng.drf->n_level_fwd : 0.0, eng.drf->n_level_fwd);
        if (args.mtp_len > 1) {
            fprintf(stderr, "mtp: %ld second guesses run, %ld the first guess's top-1, %ld in its top-%d\n",
                    eng.drf->n_guess2, eng.drf->n_guess2_top1, eng.drf->n_guess2_hit, args.topk);
        }
    }
    fprintf(stderr, "the draft's own path and bonus were exactly right at %ld of %d steps (its path averaged %.1f tokens)\n",
            gr.n_spec_hit, steps, steps ? gr.spec_len / steps : 0.0);
    fprintf(stderr, "the target accepted the draft's whole top-1 path at %ld of %d steps (it ended at an unexpanded leaf at %ld)\n",
            gr.n_path_hit, steps, gr.n_leaf);
    fprintf(stderr, "draft top-1 = target greedy at %ld of %ld expanded nodes (%.3f)\n", gr.n_agree, gr.n_expanded,
            gr.n_expanded ? (double) gr.n_agree / gr.n_expanded : 0.0);
    fprintf(stderr, "per step: draft %.0f ms (%d forwards: build %.1f, alloc %.1f, compute %.1f ms each), target %.0f ms\n",
            steps ? gr.t_draft / steps * 1e3 : 0.0, eng.drf->tm.calls, eng.drf->tm.calls ? eng.drf->tm.build / eng.drf->tm.calls * 1e3 : 0.0,
            eng.drf->tm.calls ? eng.drf->tm.alloc / eng.drf->tm.calls * 1e3 : 0.0, eng.drf->tm.calls ? eng.drf->tm.compute / eng.drf->tm.calls * 1e3 : 0.0,
            steps ? gr.t_target / steps * 1e3 : 0.0);

    fprintf(stderr, "graph cache: level graph reused %ld times, built %ld\n", eng.drf->arena_level.n_reused, eng.drf->arena_level.n_built);

    if (args.check_serial && !eng.streamer) DIE("--check-serial needs --stream");
    if (args.check_serial) {
        // the same target, one token per forward: what tree verification must reproduce (the
        // check for a target stock llama.cpp cannot run, such as --residual)
        eng.mem.clear_committed();
        eng.streamer->want_gap = true;
        std::vector<float> sgap;
        std::vector<int32_t> ser = {eng.tgt->prefill(std::vector<int32_t>(prompt.begin(), prompt.end()), 0, args.chunk)};
        sgap.push_back(eng.streamer->gap);
        std::vector<std::vector<float>> slog = {eng.streamer->logits0};
        while (ser.size() < out.size()) {
            ser.push_back(eng.tgt->prefill({ser.back()}, (int) (prompt.size() + ser.size() - 1), args.chunk));
            sgap.push_back(eng.streamer->gap);
            slog.push_back(eng.streamer->logits0);
        }
        size_t same = 0;
        while (same < out.size() && ser[same] == out[same]) ++same;
        fprintf(stderr, "serial check: %zu of %zu tokens match this target's token-by-token greedy decoding\n", same, out.size());
        if (same < out.size()) fprintf(stderr, "  specexec: '%s' | serial: '%s' (serial's top-2 logit gap there: %.4f)\n", piece(vocab, out[same]).c_str(), piece(vocab, ser[same]).c_str(), sgap[same]);
        if (same < out.size()) {
            // the same position as one row of a batched forward over prompt + the agreed tokens:
            // how far batching alone moves the logits
            eng.mem.clear_committed();
            std::vector<int32_t> all(prompt.begin(), prompt.end());
            all.insert(all.end(), ser.begin(), ser.begin() + same);
            eng.tgt->prefill(all, 0, (int) all.size());
            const std::vector<float> & b = eng.streamer->logits0, & a = slog[same];
            double mx = 0, ss = 0, sa = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = b[i] - a[i];
                mx = std::max(mx, std::fabs(d)); ss += d * d; sa += (double) a[i] * a[i];
            }
            fprintf(stderr, "  batched (%zu rows) vs serial logits there: max |diff| %.4f, rms diff %.4f (rms logit %.3f); "
                    "margin specexec-serial token: serial %.4f, batched %.4f\n", all.size(), mx, std::sqrt(ss / a.size()),
                    std::sqrt(sa / a.size()), a[out[same]] - a[ser[same]], b[out[same]] - b[ser[same]]);
            if (args.temp > 0) {
                const int64_t np = (int64_t) prompt.size() + (int64_t) same;   // the position both picked a token for
                const double dn = g_noise.at(np, out[same]) - g_noise.at(np, ser[same]);
                fprintf(stderr, "  with the noise (T g diff %.4f): noised margin specexec-serial token: serial %.4f, batched %.4f\n",
                        dn, a[out[same]] - a[ser[same]] + dn, b[out[same]] - b[ser[same]] + dn);
            }
        }
    }
    if (args.check) {
        std::vector<float> gap;
        // with a self-draft the LoRA is part of the model being checked
        std::vector<llama_token> ref = stock_greedy(eng.target.lm, prompt, (int) out.size(), args.n_ctx, gap,
                                                    eng.self_draft ? args.lora : std::string(), args.lora_scale);
        size_t same = 0;
        while (same < ref.size() && same < out.size() && ref[same] == out[same]) ++same;
        fprintf(stderr, "greedy check: %zu of %zu tokens match the target's own greedy decoding%s\n", same, out.size(),
                same == out.size() ? "" : " (first difference shown below)");
        if (same < out.size() && same < ref.size()) {
            fprintf(stderr, "  specexec: '%s' | stock: '%s' (stock's top-2 logit gap there: %.4f)\n",
                    piece(vocab, out[same]).c_str(), piece(vocab, ref[same]).c_str(), gap[same]);
        }
    }

    if (args.temp > 0) fprintf(stderr, "noise: %ld rows uploaded (%ld made ahead), %.2f ms each on the critical path\n", g_noise.n_rows,
                               g_noise.n_ahead, g_noise.n_rows ? g_noise.t_fill / g_noise.n_rows * 1e3 : 0.0);
    return 0;
}
