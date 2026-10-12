#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <queue>
#include <string>
#include <vector>

// number of draft passes used to grow a full tree, this is also the max tree depth
#define SPECEXEC_N_PASS 32

// max number of continuations considered per tree node
#define SPECEXEC_TOP_K 8

struct tree_node {
    llama_token  id;
    int          parent; // index in the tree, -1 for the root
    llama_pos    pos;
    float        logp;   // cumulative draft log-prob
    llama_seq_id seq;    // a sequence whose path goes through this node

    std::vector<int>          children;
    std::vector<llama_seq_id> seq_ids; // sequences of all leaves below this node
};

struct tree_cand {
    float       logp;
    int         parent;
    llama_token id;

    bool operator<(const tree_cand & other) const {
        return logp < other.logp;
    }
};

// push the top-k continuations of a node, using the draft logits at batch index i_batch
static void push_cands(
        llama_context * ctx_dft,
        int i_batch,
        int n_vocab,
        int i_node,
        float logp_node,
        std::priority_queue<tree_cand> & cands) {
    const float * logits = llama_get_logits_ith(ctx_dft, i_batch);

    // top-k tokens, sorted by descending logit
    llama_token top[SPECEXEC_TOP_K];
    int n_top = 0;

    for (int i = 0; i < n_vocab; ++i) {
        if (n_top == SPECEXEC_TOP_K && logits[i] <= logits[top[n_top - 1]]) {
            continue;
        }

        int j = n_top < SPECEXEC_TOP_K ? n_top++ : n_top - 1;
        for (; j > 0 && logits[top[j - 1]] < logits[i]; --j) {
            top[j] = top[j - 1];
        }
        top[j] = i;
    }

    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp(logits[i] - logits[top[0]]);
    }
    const float log_z = logits[top[0]] + (float) std::log(sum);

    for (int i = 0; i < n_top; ++i) {
        cands.push({ logp_node + logits[top[i]] - log_z, i_node, top[i] });
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    if (params.speculative.draft.mparams.path.empty()) {
        LOG_ERR("%s: --model-draft is required\n", __func__);
        return 1;
    }

    // max number of drafted tokens in the tree (the root is not counted)
    const int n_draft = params.speculative.draft.n_max;

    // max number of tree leaves, each leaf needs its own sequence
    const int n_seq = params.n_parallel;

    // max number of tree nodes added per draft pass
    const int n_beam = std::max(1, (n_draft + SPECEXEC_N_PASS - 1) / SPECEXEC_N_PASS);

    // stop growing the tree when the best candidate is less likely than this
    const float p_min = params.speculative.draft.p_min;

    if (n_draft < 1) {
        LOG_ERR("%s: --spec-draft-n-max must be >= 1\n", __func__);
        return 1;
    }

    if (n_draft + 1 > params.n_batch) {
        LOG_ERR("%s: the tree (%d tokens) does not fit in the batch (%d), increase -b\n", __func__, n_draft + 1, params.n_batch);
        return 1;
    }

    // a tree node is shared by several sequences, this needs the unified KV cache
    params.kv_unified = true;

    // the tree outputs do not map to one sampler per sequence
    params.sampling.backend_sampling = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    // load the target model, it outputs logits for every tree node
    // note: a context needs at least one output per sequence
    params.n_outputs_max         = std::max(n_draft + 1, n_seq);
    params.n_outputs_max_per_seq = n_draft + 1;

    auto llama_init_tgt = common_init_from_params(params);

    llama_model   * model_tgt = llama_init_tgt->model();
    llama_context * ctx_tgt   = llama_init_tgt->context();

    // load the draft model
    params.devices      = params.speculative.draft.devices;
    params.model        = params.speculative.draft.mparams;
    params.n_gpu_layers = params.speculative.draft.n_gpu_layers;
    params.n_outputs_max         = std::max(n_beam, n_seq);
    params.n_outputs_max_per_seq = 1;
    if (params.speculative.draft.cpuparams.n_threads > 0) {
        params.cpuparams.n_threads = params.speculative.draft.cpuparams.n_threads;
    }

    params.cpuparams_batch.n_threads = params.speculative.draft.cpuparams_batch.n_threads;
    params.tensor_buft_overrides     = params.speculative.draft.tensor_buft_overrides;

    auto llama_init_dft = common_init_from_params(params);

    llama_model   * model_dft = llama_init_dft->model();
    llama_context * ctx_dft   = llama_init_dft->context();

    if (model_tgt == NULL || ctx_tgt == NULL || model_dft == NULL || ctx_dft == NULL) {
        LOG_ERR("%s: failed to load the models\n", __func__);
        return 1;
    }

    if (!common_speculative_are_compatible(model_tgt, model_dft)) {
        LOG_ERR("%s: the draft model is not compatible with the target model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    // only draft tokens that exist in both vocabs
    const int n_vocab = std::min(llama_vocab_n_tokens(vocab_tgt), llama_vocab_n_tokens(vocab_dft));

    auto * mem_tgt = llama_get_memory(ctx_tgt);
    auto * mem_dft = llama_get_memory(ctx_dft);

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);

    const int n_ctx = std::min(llama_n_ctx(ctx_tgt), llama_n_ctx(ctx_dft));

    if (inp.empty() || (int) inp.size() + 4 > n_ctx) {
        LOG_ERR("%s: the prompt must have between 1 and %d tokens (has %d)\n", __func__, n_ctx - 4, (int) inp.size());
        return 1;
    }

    LOG("\n\n");

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    const int n_input = inp.size();

    const auto t_enc_start = ggml_time_us();

    // eval the prompt with both models, the last token becomes the root of the first tree
    for (llama_context * ctx : { ctx_tgt, ctx_dft }) {
        const int n_batch = llama_n_batch(ctx);

        for (int i = 0; i < n_input - 1; i += n_batch) {
            common_batch batch = common_batch_get_one(ctx, inp.data() + i, std::min(n_batch, n_input - 1 - i));
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("%s: failed to eval the prompt\n", __func__);
                return 1;
            }
        }
    }

    const auto t_enc_end = ggml_time_us();

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;
    int n_rounds  = 0;

    int64_t t_dft_us = 0;
    int64_t t_tgt_us = 0;

    llama_token id_last = inp.back();
    llama_pos   n_past  = n_input - 1;

    bool has_eos = false;

    struct common_sampler * smpl = common_sampler_init(model_tgt, params.sampling);

    common_batch batch_dft(ctx_dft);
    common_batch batch_tgt(ctx_tgt);

    std::vector<tree_node> nodes;
    std::vector<int>       added;

    const auto t_dec_start = ggml_time_us();

    while (!has_eos && (params.n_predict < 0 || n_predict < params.n_predict)) {
        // the tree needs KV cells until the next cleanup
        const int n_draft_cur = std::min(n_draft, n_ctx - (int) n_past - 1);
        if (n_draft_cur < 1) {
            LOG_INF("\n%s: the context is full\n", __func__);
            break;
        }

        std::priority_queue<tree_cand> cands;

        nodes.clear();
        nodes.push_back({ id_last, -1, n_past, 0.0f, 0, {}, {} });

        int n_seq_cur = 1;

        const auto t_dft_start = ggml_time_us();

        batch_dft.clear();
        batch_dft.add(id_last, n_past, 0, true);
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
            LOG_ERR("\n%s: failed to eval the draft model\n", __func__);
            return 1;
        }

        push_cands(ctx_dft, 0, n_vocab, 0, 0.0f, cands);

        // grow the tree: always add the most likely continuations first
        while ((int) nodes.size() < n_draft_cur + 1 && !cands.empty()) {
            batch_dft.clear();
            added.clear();

            while ((int) nodes.size() < n_draft_cur + 1 && (int) added.size() < n_beam && !cands.empty()) {
                const tree_cand cand = cands.top();

                if (std::exp(cand.logp) < p_min) {
                    break;
                }

                cands.pop();

                llama_seq_id seq = nodes[cand.parent].seq;

                if (!nodes[cand.parent].children.empty()) {
                    if (n_seq_cur >= n_seq) {
                        continue;
                    }

                    // new branch: the new sequence shares the path from the root to the parent
                    seq = n_seq_cur++;
                    llama_memory_seq_rm(mem_dft, seq, -1, -1);
                    llama_memory_seq_cp(mem_dft, nodes[cand.parent].seq, seq, -1, nodes[cand.parent].pos + 1);
                }

                const int i_node = nodes.size();

                nodes.push_back({ cand.id, cand.parent, nodes[cand.parent].pos + 1, cand.logp, seq, {}, {} });
                nodes[cand.parent].children.push_back(i_node);

                added.push_back(i_node);
                batch_dft.add(cand.id, nodes[i_node].pos, seq, true);
            }

            if (added.empty()) {
                break;
            }

            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
                LOG_ERR("\n%s: failed to eval the draft model\n", __func__);
                return 1;
            }

            for (int i = 0; i < (int) added.size(); ++i) {
                const tree_node & node = nodes[added[i]];

                if (!llama_vocab_is_eog(vocab_dft, node.id)) {
                    push_cands(ctx_dft, i, n_vocab, added[i], node.logp, cands);
                }
            }
        }

        const auto t_tgt_start = ggml_time_us();

        // a node belongs to the sequences of all leaves below it
        for (int i = (int) nodes.size() - 1; i >= 0; --i) {
            if (nodes[i].children.empty()) {
                nodes[i].seq_ids = { nodes[i].seq };
            }
            if (i > 0) {
                auto & seq_ids = nodes[nodes[i].parent].seq_ids;
                seq_ids.insert(seq_ids.end(), nodes[i].seq_ids.begin(), nodes[i].seq_ids.end());
            }
        }

        for (llama_seq_id s = 1; s < n_seq_cur; ++s) {
            llama_memory_seq_cp(mem_tgt, 0, s, -1, -1);
        }

        // eval the whole tree with the target model, parents are always added before their children
        batch_tgt.clear();
        for (const auto & node : nodes) {
            batch_tgt.add(node.id, node.pos, node.seq_ids, true);
        }

        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) != 0) {
            LOG_ERR("\n%s: failed to eval the target model\n", __func__);
            return 1;
        }

        // the backend can be async, wait for it to get the real target time
        llama_synchronize(ctx_tgt);

        const auto t_tgt_end = ggml_time_us();

        // walk the tree with the tokens sampled from the target model
        int cur = 0;
        int n_accept_cur = 0;

        while (true) {
            id_last = common_sampler_sample(smpl, ctx_tgt, cur);

            common_sampler_accept(smpl, id_last, true);

            LOG("%s", common_token_to_piece(ctx_tgt, id_last).c_str());

            ++n_predict;

            if (llama_vocab_is_eog(vocab_tgt, id_last)) {
                has_eos = true;
                break;
            }

            if (params.n_predict >= 0 && n_predict >= params.n_predict) {
                break;
            }

            int next = -1;
            for (int c : nodes[cur].children) {
                if (nodes[c].id == id_last) {
                    next = c;
                    break;
                }
            }

            if (next < 0) {
                break;
            }

            cur = next;
            ++n_accept_cur;
        }

        // keep only the accepted path, as sequence 0
        n_past = nodes[cur].pos + 1;

        for (auto * mem : { mem_tgt, mem_dft }) {
            const llama_seq_id s_keep = nodes[cur].seq;

            llama_memory_seq_rm  (mem, s_keep, n_past, -1);
            llama_memory_seq_keep(mem, s_keep);
            llama_memory_seq_cp  (mem, s_keep, 0, -1, -1);
            llama_memory_seq_keep(mem, 0);
        }

        LOG_DBG("round %d: tree = %d, leaves = %d, accepted = %d, draft = %.1f ms, target = %.1f ms\n",
                n_rounds, (int) nodes.size() - 1, n_seq_cur, n_accept_cur, (t_tgt_start - t_dft_start) / 1e3, (t_tgt_end - t_tgt_start) / 1e3);

        n_drafted += nodes.size() - 1;
        n_accept  += n_accept_cur;
        n_rounds  += 1;

        t_dft_us += t_tgt_start - t_dft_start;
        t_tgt_us += t_tgt_end   - t_tgt_start;
    }

    const auto t_dec_end = ggml_time_us();

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, n_input   / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", n_draft);
    LOG_INF("n_seq     = %d\n", n_seq);
    LOG_INF("n_beam    = %d\n", n_beam);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_rounds  = %d\n", n_rounds);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("tokens per target pass = %.3f\n", n_rounds > 0 ? (float) n_predict / n_rounds : 0.0f);
    LOG_INF("draft  time per round  = %.1f ms\n", n_rounds > 0 ? t_dft_us / 1e3 / n_rounds : 0.0);
    LOG_INF("target time per round  = %.1f ms\n", n_rounds > 0 ? t_tgt_us / 1e3 / n_rounds : 0.0);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    llama_perf_context_print(ctx_dft);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl);

    common_sampler_free(smpl);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
