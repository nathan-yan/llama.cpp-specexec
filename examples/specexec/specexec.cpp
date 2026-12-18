#include "arg.h"
#include "chat.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

// smooths the output: tokens are generated in bursts (one per target pass) and printed one by one at a steady rate
// printing starts once n_target tokens are buffered, then the rate follows the generation rate,
// faster when the buffer holds more than n_target tokens and slower when it holds less
struct token_buffer {
    const int n_target; // 0 = print the tokens as they are generated

    std::mutex              mtx;
    std::condition_variable cv;
    std::deque<std::string> pieces;

    bool    done      = false;
    int     n_pushed  = 0;
    int64_t t_start_us;
    int64_t t_done_us = 0;

    std::thread worker;

    token_buffer(int n_target) : n_target(n_target), t_start_us(ggml_time_us()) {
        if (n_target > 0) {
            worker = std::thread([this] { run(); });
        }
    }

    ~token_buffer() {
        finish();
    }

    void push(const std::string & piece) {
        if (n_target <= 0) {
            LOG("%s", piece.c_str());
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            pieces.push_back(piece);
            n_pushed++;
        }
        cv.notify_one();
    }

    // no more tokens, wait for the buffer to be printed
    void finish() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!done) {
                done      = true;
                t_done_us = ggml_time_us();
            }
        }
        cv.notify_one();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void run() {
        std::unique_lock<std::mutex> lock(mtx);

        cv.wait(lock, [&] { return done || (int) pieces.size() >= n_target; });

        while (true) {
            cv.wait(lock, [&] { return done || !pieces.empty(); });
            if (pieces.empty()) {
                break;
            }

            // proportional control around the generation rate, no need to slow down once generation is done
            const double t_gen  = ((done ? t_done_us : ggml_time_us()) - t_start_us) / 1e6;
            const double rate   = n_pushed / std::max(t_gen, 1e-3);
            double       factor = (double) pieces.size() / n_target;
            if (done) {
                factor = std::max(factor, 1.0);
            }
            factor = std::clamp(factor, 0.25, 4.0);

            const std::string piece = std::move(pieces.front());
            pieces.pop_front();

            lock.unlock();
            LOG("%s", piece.c_str());
            std::this_thread::sleep_for(std::chrono::duration<double>(1.0 / (rate * factor)));
            lock.lock();
        }
    }
};

// a token scored by the draft model, it is not always part of the final tree
struct tree_node {
    llama_token id;
    int         parent; // index in nodes, -1 for the root
    llama_pos   pos;
    float       logp;   // cumulative draft log-prob

    // draft model state
    llama_seq_id seq_dft        = -1; // a draft sequence through this node, -1 if not evaluated
    int          n_children_dft = 0;  // number of evaluated children

    // final tree state
    int          i_tgt   = -1; // index in the target batch, -1 if not in the tree
    llama_seq_id seq_tgt = -1; // a target sequence through this node

    std::vector<int>          children; // children in the tree
    std::vector<llama_seq_id> seq_ids;  // target sequences of all leaves below this node
};

// a node waiting to be evaluated by the draft model
struct tree_cand {
    float logp;
    int   i_node;

    bool operator<(const tree_cand & other) const {
        return logp < other.logp;
    }
};

// min-heap with the best cumulative log-probs seen while growing a tree
typedef std::priority_queue<float, std::vector<float>, std::greater<float>> tree_best;

// log of the softmax normalizer of a row of logits, scaled by 1/temp
static float calc_log_z(const float * logits, int n_vocab, float temp = 1.0f) {
    float logit_max = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        logit_max = std::max(logit_max, logits[i]);
    }
    logit_max /= temp;

    double sum = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum += std::exp(logits[i] / temp - logit_max);
    }

    return logit_max + (float) std::log(sum);
}

// the draft log-probs of a row of logits: softmax with temperature, then the most likely token is capped at p_max
// the excess goes to the other tokens in proportion, p_max >= 0.5 keeps the most likely token first
struct draft_probs {
    const float * logits;
    const float   temp;

    float log_z;
    int   i_top    = 0;
    float off_top  = 0.0f; // log-prob offsets from the cap
    float off_rest = 0.0f;

    draft_probs(const float * logits, int n_vocab, float temp, float p_max) : logits(logits), temp(temp) {
        log_z = calc_log_z(logits, n_vocab, temp);

        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[i_top]) {
                i_top = i;
            }
        }

        const float logp_top = logits[i_top] / temp - log_z;
        if (p_max < 1.0f && logp_top > std::log(p_max)) {
            // the mass of the other tokens, summed directly as 1 - p_top cancels when p_top is close to 1
            double sum = 0.0;
            for (int i = 0; i < n_vocab; ++i) {
                if (i != i_top) {
                    sum += std::exp((logits[i] - logits[i_top]) / temp);
                }
            }
            const float logp_rest = logits[i_top] / temp + (float) std::log(sum) - log_z;

            off_top  = std::log(p_max)    - logp_top;
            off_rest = std::log1p(-p_max) - logp_rest;
        }
    }

    float logp(int i) const {
        // clamp the rounding errors, a child must not be more likely than its parent
        return std::min(0.0f, logits[i] / temp - log_z + (i == i_top ? off_top : off_rest));
    }
};

// score the continuations of a node, using the draft logits at batch index i_batch
// keeps only the ones that can still be among the n_max best tokens
static void push_cands(
        llama_context * ctx_dft,
        int i_batch,
        int n_vocab,
        float temp,
        float p_max,
        int i_node,
        size_t n_max,
        std::vector<llama_token_data> & buf,
        std::vector<tree_node> & nodes,
        std::priority_queue<tree_cand> & cands,
        tree_best & best) {
    const draft_probs probs(llama_get_logits_ith(ctx_dft, i_batch), n_vocab, temp, p_max);

    const float     logp_node = nodes[i_node].logp;
    const llama_pos pos       = nodes[i_node].pos + 1;

    const float thold = best.size() < n_max ? -INFINITY : best.top();

    buf.clear();
    for (int i = 0; i < n_vocab; ++i) {
        const float logp = logp_node + probs.logp(i);
        if (logp > thold) {
            buf.push_back({ i, logp, 0.0f });
        }
    }

    if (buf.size() > n_max) {
        std::nth_element(buf.begin(), buf.begin() + n_max, buf.end(), [](const llama_token_data & a, const llama_token_data & b) {
            return a.logit > b.logit;
        });
        buf.resize(n_max);
    }

    for (const auto & cur : buf) {
        if (best.size() < n_max) {
            best.push(cur.logit);
        } else if (cur.logit > best.top()) {
            best.pop();
            best.push(cur.logit);
        } else {
            continue;
        }

        cands.push({ cur.logit, (int) nodes.size() });

        tree_node node;
        node.id     = cur.id;
        node.parent = i_node;
        node.pos    = pos;
        node.logp   = cur.logit;
        nodes.push_back(node);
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

    // max number of draft passes per tree, the first one evaluates the root
    // this is also the max tree depth
    const int n_pass = params.speculative.draft.n_pass;

    // max number of tokens evaluated per draft pass
    const int n_beam = params.speculative.draft.n_beam > 0
        ? params.speculative.draft.n_beam
        : std::max(1, (n_draft + n_pass - 1) / n_pass);

    // stop growing the tree when the best candidate is less likely than this
    const float p_min = params.speculative.draft.p_min;

    // temperature of the draft probabilities, > 1 spreads the tree over more branches
    const float temp_dft = params.speculative.draft.temp;

    // cap of the most likely draft token, the excess goes to the other tokens
    const float p_max_dft = params.speculative.draft.p_max;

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

    // format the prompt with the chat template of the target model, if it has one
    std::string prompt = params.prompt;
    {
        auto chat_templates = common_chat_templates_init(model_tgt, params.chat_template);

        const bool use_chat = params.conversation_mode == COMMON_CONVERSATION_MODE_AUTO
            ? common_chat_templates_was_explicit(chat_templates.get())
            : params.conversation_mode == COMMON_CONVERSATION_MODE_ENABLED;

        if (use_chat) {
            common_chat_templates_inputs inputs;
            inputs.use_jinja             = params.use_jinja;
            inputs.add_generation_prompt = true;
            inputs.enable_thinking       = params.enable_reasoning != 0;
            inputs.chat_template_kwargs  = params.default_template_kwargs;

            if (!params.system_prompt.empty()) {
                common_chat_msg msg;
                msg.role    = "system";
                msg.content = params.system_prompt;
                inputs.messages.push_back(msg);
            }

            common_chat_msg msg;
            msg.role    = "user";
            msg.content = params.prompt;
            inputs.messages.push_back(msg);

            prompt = common_chat_templates_apply(chat_templates.get(), inputs).prompt;

            LOG_INF("%s: formatted the prompt with the chat template (disable with -no-cnv)\n", __func__);
        }
    }

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, prompt, true, true);

    const int n_ctx = std::min(llama_n_ctx(ctx_tgt), llama_n_ctx(ctx_dft));

    if (inp.empty() || (int) inp.size() + 4 > n_ctx) {
        LOG_ERR("%s: the prompt must have between 1 and %d tokens (has %d)\n", __func__, n_ctx - 4, (int) inp.size());
        return 1;
    }

    LOG("\n\n");

    // the text so far, for the trace
    std::string text;

    for (auto id : inp) {
        const std::string piece = common_token_to_piece(ctx_tgt, id);
        LOG("%s", piece.c_str());
        text += piece;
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
    int n_eval_total = 0;
    int n_pass_total = 0;

    int64_t t_dft_us = 0;
    int64_t t_tgt_us = 0;

    llama_token id_last = inp.back();
    llama_pos   n_past  = n_input - 1;

    bool has_eos = false;

    struct common_sampler * smpl = common_sampler_init(model_tgt, params.sampling);

    common_batch batch_dft(ctx_dft);
    common_batch batch_tgt(ctx_tgt);

    std::vector<tree_node>        nodes;
    std::vector<llama_token_data> buf;
    std::vector<int>              added;
    std::vector<int>              order;
    std::vector<int>              tree;

    // accepted tokens that the draft model did not evaluate yet
    llama_tokens pending;

    const auto t_dec_start = ggml_time_us();

    token_buffer out(params.speculative.n_buffer);

    // the trace is a json array with one entry per round, written as the rounds complete
    std::ofstream trace;
    if (!params.speculative.trace_file.empty()) {
        trace.open(params.speculative.trace_file);
        if (!trace) {
            LOG_ERR("%s: failed to open the trace file '%s'\n", __func__, params.speculative.trace_file.c_str());
            return 1;
        }
        trace << "[";
    }

    std::string text_round;

    while (!has_eos && (params.n_predict < 0 || n_predict < params.n_predict)) {
        // the tree needs KV cells until the next cleanup
        const int n_free      = n_ctx - (int) n_past - 1;
        const int n_draft_cur = std::min(n_draft, n_free);
        if (n_draft_cur < 1) {
            LOG_INF("\n%s: the context is full\n", __func__);
            break;
        }

        std::priority_queue<tree_cand> cands;
        tree_best best;

        nodes.clear();
        {
            tree_node root;
            root.id      = id_last;
            root.parent  = -1;
            root.pos     = n_past;
            root.logp    = 0.0f;
            root.seq_dft = 0;
            nodes.push_back(root);
        }

        int n_seq_dft  = 1;
        int n_eval_dft = 0;
        int n_pass_dft = 1;

        const auto t_dft_start = ggml_time_us();

        batch_dft.clear();
        for (size_t i = 0; i < pending.size(); ++i) {
            batch_dft.add(pending[i], n_past - pending.size() + i, 0, false);
        }
        batch_dft.add(id_last, n_past, 0, true);
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
            LOG_ERR("\n%s: failed to eval the draft model\n", __func__);
            return 1;
        }

        push_cands(ctx_dft, pending.size(), n_vocab, temp_dft, p_max_dft, 0, n_draft_cur, buf, nodes, cands, best);

        // each pass evaluates the most likely tokens that have no continuations yet
        // it stops when none of them is among the n_draft best tokens
        // note: this can evaluate more than n_draft tokens, the extra ones are not added to the tree
        while (n_pass_dft < n_pass) {
            batch_dft.clear();
            added.clear();

            const float thold = (int) best.size() < n_draft_cur ? -INFINITY : best.top();

            while ((int) added.size() < n_beam && n_eval_dft < n_free && !cands.empty()) {
                const tree_cand cand = cands.top();

                if (cand.logp < thold || std::exp(cand.logp) < p_min) {
                    break;
                }

                cands.pop();

                tree_node & node   = nodes[cand.i_node];
                tree_node & parent = nodes[node.parent];

                if (llama_vocab_is_eog(vocab_dft, node.id)) {
                    continue;
                }

                llama_seq_id seq = parent.seq_dft;

                if (parent.n_children_dft > 0) {
                    if (n_seq_dft >= n_seq) {
                        continue;
                    }

                    // new branch: the new sequence shares the path from the root to the parent
                    seq = n_seq_dft++;
                    llama_memory_seq_rm(mem_dft, seq, -1, -1);
                    llama_memory_seq_cp(mem_dft, parent.seq_dft, seq, -1, parent.pos + 1);
                }

                parent.n_children_dft++;
                node.seq_dft = seq;

                added.push_back(cand.i_node);
                batch_dft.add(node.id, node.pos, seq, true);

                ++n_eval_dft;
            }

            if (added.empty()) {
                break;
            }

            if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
                LOG_ERR("\n%s: failed to eval the draft model\n", __func__);
                return 1;
            }

            for (int i = 0; i < (int) added.size(); ++i) {
                push_cands(ctx_dft, i, n_vocab, temp_dft, p_max_dft, added[i], n_draft_cur, buf, nodes, cands, best);
            }

            ++n_pass_dft;
        }

        const auto t_tgt_start = ggml_time_us();

        // the tree is made of the n_draft most likely tokens
        // a parent is always more likely than its children, so it comes first
        order.resize(nodes.size() - 1);
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i + 1;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return nodes[a].logp != nodes[b].logp ? nodes[a].logp > nodes[b].logp : a < b;
        });

        int n_seq_tgt = 1;

        nodes[0].i_tgt   = 0;
        nodes[0].seq_tgt = 0;

        tree.clear();
        tree.push_back(0);

        for (int i : order) {
            if ((int) tree.size() >= n_draft_cur + 1) {
                break;
            }

            tree_node & node   = nodes[i];
            tree_node & parent = nodes[node.parent];

            if (parent.i_tgt < 0) {
                continue;
            }

            llama_seq_id seq = parent.seq_tgt;

            if (!parent.children.empty()) {
                if (n_seq_tgt >= n_seq) {
                    continue;
                }
                seq = n_seq_tgt++;
            }

            node.i_tgt   = tree.size();
            node.seq_tgt = seq;

            parent.children.push_back(i);
            tree.push_back(i);
        }

        // a node belongs to the sequences of all leaves below it
        for (int i = (int) tree.size() - 1; i >= 0; --i) {
            tree_node & node = nodes[tree[i]];

            if (node.children.empty()) {
                node.seq_ids = { node.seq_tgt };
            }
            if (i > 0) {
                auto & seq_ids = nodes[node.parent].seq_ids;
                seq_ids.insert(seq_ids.end(), node.seq_ids.begin(), node.seq_ids.end());
            }
        }

        for (llama_seq_id s = 1; s < n_seq_tgt; ++s) {
            llama_memory_seq_cp(mem_tgt, 0, s, -1, -1);
        }

        // eval the whole tree with the target model, parents are always added before their children
        batch_tgt.clear();
        for (int i : tree) {
            batch_tgt.add(nodes[i].id, nodes[i].pos, nodes[i].seq_ids, true);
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

        text_round.clear();

        while (true) {
            id_last = common_sampler_sample(smpl, ctx_tgt, nodes[cur].i_tgt);

            common_sampler_accept(smpl, id_last, true);

            const std::string piece = common_token_to_piece(ctx_tgt, id_last);
            out.push(piece);
            text_round += piece;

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

        {
            const llama_seq_id s_keep = nodes[cur].seq_tgt;

            llama_memory_seq_rm  (mem_tgt, s_keep, n_past, -1);
            llama_memory_seq_keep(mem_tgt, s_keep);
            llama_memory_seq_cp  (mem_tgt, s_keep, 0, -1, -1);
            llama_memory_seq_keep(mem_tgt, 0);
        }

        // the last accepted tokens can be missing in the draft model
        {
            int i_dft = cur;

            pending.clear();
            while (nodes[i_dft].seq_dft < 0) {
                pending.insert(pending.begin(), nodes[i_dft].id);
                i_dft = nodes[i_dft].parent;
            }

            const llama_seq_id s_keep = nodes[i_dft].seq_dft;

            llama_memory_seq_rm  (mem_dft, s_keep, nodes[i_dft].pos + 1, -1);
            llama_memory_seq_keep(mem_dft, s_keep);
            llama_memory_seq_cp  (mem_dft, s_keep, 0, -1, -1);
            llama_memory_seq_keep(mem_dft, 0);
        }

        if (trace.is_open()) {
            std::vector<bool> accepted(tree.size(), false);
            for (int i = cur; i >= 0; i = nodes[i].parent) {
                accepted[nodes[i].i_tgt] = true;
            }

            // the target logits of a node score its children
            const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);

            std::vector<float> log_z_tgt(tree.size());
            for (size_t i = 0; i < tree.size(); ++i) {
                log_z_tgt[i] = calc_log_z(llama_get_logits_ith(ctx_tgt, i), n_vocab_tgt);
            }

            json j_tree = json::array();
            for (size_t i = 0; i < tree.size(); ++i) {
                const tree_node & node = nodes[tree[i]];

                json j_node = {
                    { "index",    i },
                    { "token",    node.id },
                    { "piece",    common_token_to_piece(ctx_tgt, node.id) },
                    { "parent",   i > 0 ? nodes[node.parent].i_tgt : -1 },
                    { "accepted", (bool) accepted[i] },
                };

                if (i > 0) {
                    const tree_node & parent = nodes[node.parent];

                    j_node["logp_draft"]  = node.logp - parent.logp;
                    j_node["logp_target"] = llama_get_logits_ith(ctx_tgt, parent.i_tgt)[node.id] - log_z_tgt[parent.i_tgt];
                } else {
                    j_node["logp_draft"]  = nullptr;
                    j_node["logp_target"] = nullptr;
                }

                j_tree.push_back(std::move(j_node));
            }

            // the token sampled by the target model after the last accepted node
            json j_target = {
                { "token",       id_last },
                { "piece",       common_token_to_piece(ctx_tgt, id_last) },
                { "parent",      nodes[cur].i_tgt },
                { "logp_draft",    nullptr },
                { "rank_draft",    nullptr },
                { "top_pct_draft", nullptr },
                { "logp_target", llama_get_logits_ith(ctx_tgt, nodes[cur].i_tgt)[id_last] - log_z_tgt[nodes[cur].i_tgt] },
            };

            // the draft logits of the last accepted node are gone or were never computed, eval it again
            // the pending tokens are evaluated here instead of in the next round, so the draft state is the same
            {
                const llama_tokens toks = pending.empty() ? llama_tokens{ nodes[cur].id } : pending;
                const llama_pos    p0   = nodes[cur].pos + 1 - (llama_pos) toks.size();

                llama_memory_seq_rm(mem_dft, 0, p0, -1);

                batch_dft.clear();
                for (size_t i = 0; i < toks.size(); ++i) {
                    batch_dft.add(toks[i], p0 + i, 0, i + 1 == toks.size());
                }
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_dft.get()) != 0) {
                    LOG_ERR("\n%s: failed to eval the draft model\n", __func__);
                    return 1;
                }

                pending.clear();

                if (id_last < n_vocab) {
                    const float * logits = llama_get_logits_ith(ctx_dft, -1);
                    j_target["logp_draft"] = draft_probs(logits, n_vocab, temp_dft, p_max_dft).logp(id_last);

                    // 1 = the most likely draft token
                    int rank = 1;
                    for (int i = 0; i < n_vocab; ++i) {
                        rank += logits[i] > logits[id_last];
                    }
                    j_target["rank_draft"]    = rank;
                    j_target["top_pct_draft"] = 100.0 * rank / n_vocab;
                }
            }

            const json j_round = {
                { "round",     n_rounds },
                { "prompt",    text },
                { "tree",      std::move(j_tree) },
                { "target",    j_target },
                { "generated", text_round },
            };

            trace << (n_rounds > 0 ? ",\n" : "\n") << j_round.dump(-1, ' ', false, json::error_handler_t::replace);
        }

        text += text_round;

        LOG_DBG("round %d: tree = %d, leaves = %d, scored = %d, draft evals = %d in %d passes, accepted = %d, draft = %.1f ms, target = %.1f ms\n",
                n_rounds, (int) tree.size() - 1, n_seq_tgt, (int) nodes.size() - 1, n_eval_dft, n_pass_dft, n_accept_cur,
                (t_tgt_start - t_dft_start) / 1e3, (t_tgt_end - t_tgt_start) / 1e3);

        n_drafted += tree.size() - 1;
        n_accept  += n_accept_cur;
        n_rounds  += 1;
        n_eval_total += n_eval_dft;
        n_pass_total += n_pass_dft;

        t_dft_us += t_tgt_start - t_dft_start;
        t_tgt_us += t_tgt_end   - t_tgt_start;
    }

    const auto t_dec_end = ggml_time_us();

    out.finish();

    if (trace.is_open()) {
        trace << "\n]\n";
        trace.close();
        LOG_INF("\n%s: wrote the trace of %d rounds to '%s'\n", __func__, n_rounds, params.speculative.trace_file.c_str());
    }

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, n_input   / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", n_draft);
    LOG_INF("n_seq     = %d\n", n_seq);
    LOG_INF("n_beam    = %d\n", n_beam);
    LOG_INF("n_pass    = %d\n", n_pass);
    LOG_INF("temp_dft  = %.2f\n", temp_dft);
    LOG_INF("p_max_dft = %.2f\n", p_max_dft);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_rounds  = %d\n", n_rounds);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("draft evals per round  = %.1f\n", n_rounds > 0 ? (float) n_eval_total / n_rounds : 0.0f);
    LOG_INF("draft passes per round = %.1f\n", n_rounds > 0 ? (float) n_pass_total / n_rounds : 0.0f);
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
