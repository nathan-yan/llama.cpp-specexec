// llama-specexec-server: an OpenAI-compatible HTTP server over the specexec-hybrid engine (engine.h).
// The HTTP layer, chat templating and the streaming chat parser are llama-server's (server-http,
// oaicompat_chat_params_parse, common_chat_session); the engine runs in-process on one worker thread
// that owns the GPU, and requests wait in a FIFO queue. Each engine step (one tree verification)
// becomes one SSE chunk.
//
// --dflash: DDTree mode (dflash.h) instead of specexec, on a target given alone (-m, --stream --resident-head):
// a DFlash2 draft's DDTree per step (--dd-budget, --dd-temp, --dd-no-noise), with the same API, sampling,
// streaming, elastic residency and prefix cache.

#include "dflash.h"

#include "chat.h"
#include "common.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-http.h"
#include "server-task.h"

#include <atomic>
#include <condition_variable>
#include <csignal>
#include <pthread.h>
#include <deque>
#include <mutex>
#include <random>

using json = common_json;

struct server_args_t {
    common_params http;                    // only the HTTP fields are used
    std::string alias = "specexec";
    std::string reasoning_effort;          // empty: the template's default (xhigh for Qwen3.8)
    float draft_temp_sampled = 0.7f;       // the draft temperature sampled requests default to (greedy: --draft-temp)
    int   sampled_top_k = 20;              // what a sampled request without top_k / top_p gets (Qwen's recommended
    float sampled_top_p = 0.95f;           // values, and the setting the noise-aware drafting was tuned on)
    std::string chat_template_file;
    std::string log_requests;              // append each generation request's body here (JSONL), to see what a client sends
};

// the text of a token as the client sees it: control tokens (<|im_end|>) render empty, added
// tokens like <think> and <tool_call> render as text
static std::string out_piece(const llama_vocab * vocab, llama_token t) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
    return n > 0 ? std::string(buf, n) : std::string();
}

enum class api_t { chat, completions_oai, completion };

// one request, shared by the HTTP thread that made it and the worker that runs it
struct job_t {
    api_t api = api_t::chat;
    bool stream = false, include_usage = false, return_tokens = false;
    // stream_options.continuous_usage_stats (vLLM's name) or timings_per_token (llama-server's): every
    // chunk carries the running usage, so a client can show tokens/s live; a chunk is one engine step,
    // often 10-30 tokens, so counting chunks says little
    bool continuous_usage = false;
    int n_generated = 0;                   // tokens the engine has produced so far (EOS included)
    double t_first = 0;                    // when the first token arrived (end of prefill)
    std::string id, model;
    std::vector<llama_token> prompt;
    gen_params p;
    uint64_t seed = 0;
    std::vector<std::string> stops;
    std::unique_ptr<task_result_state> chat;   // the chat parser (chat api only)

    std::atomic<bool> cancelled{false};
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> chunks;        // SSE events ready to send (stream)
    json result;                           // the response body (non-stream), or an error
    int status = 200;
    bool done = false;

    void push(std::string s) {
        std::lock_guard<std::mutex> lk(m);
        chunks.push_back(std::move(s));
        cv.notify_all();
    }
    void finish(json r = nullptr, int st = 200) {
        std::lock_guard<std::mutex> lk(m);
        if (!r.is_null()) result = std::move(r);
        status = st;
        done = true;
        cv.notify_all();
    }
};
using job_ptr = std::shared_ptr<job_t>;

struct server_t {
    engine_t & eng;
    const server_args_t & sa;
    server_chat_params chat_params;
    int usable_ctx = 0;                    // the longest prompt + output the engine can reach

    std::mutex qm;
    std::condition_variable qcv;
    std::deque<job_ptr> queue;
    std::atomic<bool> busy{false}, quit{false};
    std::atomic<long> n_served{0};

    server_t(engine_t & e, const server_args_t & s) : eng(e), sa(s) {}

    void submit(const job_ptr & j) {
        std::lock_guard<std::mutex> lk(qm);
        queue.push_back(j);
        qcv.notify_all();
    }

    size_t queued() {
        std::lock_guard<std::mutex> lk(qm);
        return queue.size();
    }

    void worker() {
        while (true) {
            job_ptr j;
            {
                std::unique_lock<std::mutex> lk(qm);
                qcv.wait(lk, [&] { return quit || !queue.empty(); });
                if (quit) break;
                j = queue.front();
                queue.pop_front();
                busy = true;
            }
            if (!j->cancelled) {
                try {
                    run(*j);
                } catch (const std::exception & e) {
                    fail(*j, e.what());
                }
            } else {
                j->finish();
            }
            busy = false;
        }
        std::lock_guard<std::mutex> lk(qm);
        for (auto & j : queue) { j->cancelled = true; j->finish(); }
        queue.clear();
    }

    static void fail(job_t & j, const std::string & msg) {
        json e = format_error_response(msg, ERROR_TYPE_SERVER);
        if (j.stream) j.push(format_oai_sse(json{{"error", e}}));
        j.finish(json{{"error", e}}, 500);
    }

    json chunk_base(const job_t & j, const char * object) const {
        return json{{"id", j.id}, {"created", std::time(nullptr)}, {"model", j.model}, {"object", object}};
    }

    json chat_chunk(const job_t & j, json delta, json finish_reason = nullptr) const {
        json c = chunk_base(j, "chat.completion.chunk");
        c["choices"] = json::array({json{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish_reason)}}});
        add_running_usage(j, c);
        return c;
    }

    static void add_running_usage(const job_t & j, json & c) {
        if (!j.continuous_usage || j.n_generated == 0) return;
        const int np = (int) j.prompt.size();
        c["usage"] = {{"prompt_tokens", np}, {"completion_tokens", j.n_generated}, {"total_tokens", np + j.n_generated}};
        const double ms = (now_s() - j.t_first) * 1e3;
        c["timings"] = {{"predicted_n", j.n_generated}, {"predicted_ms", ms},
                        {"predicted_per_second", ms > 0 ? (j.n_generated - 1) / (ms / 1e3) : 0.0}};
    }

    json text_chunk(const job_t & j, const std::string & text, json finish_reason = nullptr) const {
        if (j.api == api_t::completion) {
            return json{{"content", text}, {"stop", !finish_reason.is_null()}};
        }
        json c = chunk_base(j, "text_completion");
        c["choices"] = json::array({json{{"index", 0}, {"text", text}, {"logprobs", nullptr}, {"finish_reason", std::move(finish_reason)}}});
        add_running_usage(j, c);
        return c;
    }

    // send what the parser makes of the newly released text (chat), or the text itself
    void emit(job_t & j, const common_chat_input & added, bool final) {
        if (j.api != api_t::chat) {
            if (j.stream && !added.empty()) j.push(format_oai_sse(text_chunk(j, added.text)));
            return;
        }
        std::vector<common_chat_msg_diff> diffs;
        j.chat->update_chat_msg(added, !final, diffs, /* filter_tool_calls */ j.stream);
        if (!j.stream) return;
        for (const auto & d : diffs) j.push(format_oai_sse(chat_chunk(j, server_chat_msg_diff_to_json_oaicompat(d))));
    }

    void run(job_t & j) {
        const llama_vocab * vocab = eng.vocab;
        common_chat_input gen;             // generated text with its tokens, stop string removed
        size_t n_sent = 0;                 // bytes of gen released to the parser / client
        bool hit_eos = false, hit_stop = false;

        if (j.stream && j.api == api_t::chat) {
            j.push(format_oai_sse(chat_chunk(j, json{{"role", "assistant"}, {"content", nullptr}})));
        }

        auto release = [&](size_t end) {
            if (end <= n_sent) return;
            common_chat_input c;
            c.text.assign(gen.text, n_sent, end - n_sent);
            c.tokens.assign(gen.tokens.begin() + n_sent, gen.tokens.begin() + end);
            n_sent = end;
            emit(j, c, false);
        };

        auto on_tokens = [&](const int32_t * toks, size_t n) -> bool {
            if (j.n_generated == 0) j.t_first = now_s();
            j.n_generated += (int) n;
            for (size_t i = 0; i < n && !hit_eos; ++i) {
                if (llama_vocab_is_eog(vocab, toks[i])) { hit_eos = true; break; }
                gen.append(out_piece(vocab, toks[i]), toks[i]);
            }
            // hold back an incomplete UTF-8 tail, then any text a stop string could still start in
            size_t end = validate_utf8(gen.text);
            if (end < n_sent) end = n_sent;
            if (!j.stops.empty() && end > n_sent) {
                const size_t from = n_sent;
                size_t stop_at = std::string::npos;
                for (const auto & s : j.stops) {
                    const size_t pos = gen.text.find(s, from);
                    if (pos != std::string::npos && pos < stop_at) stop_at = pos;
                }
                if (stop_at != std::string::npos) {
                    gen.truncate(stop_at);
                    hit_stop = true;
                    release(stop_at);
                    return false;
                }
                const std::string_view tail(gen.text.data() + from, end - from);
                for (const auto & s : j.stops) {
                    const size_t pos = string_find_partial_stop(tail, s);
                    if (pos != std::string::npos) end = std::min(end, from + pos);
                }
            }
            release(end);
            return !j.cancelled && !hit_eos;
        };

        const gen_t g = eng.generate(j.prompt, j.p, on_tokens);
        n_served++;

        if (j.cancelled) {
            fprintf(stderr, "req %s: cancelled after %zu tokens\n", j.id.c_str(), g.out.size());
            j.finish();
            return;
        }

        // the held-back tail is real output once nothing can follow it (after a stop string it is empty)
        {
            common_chat_input c;
            c.text.assign(gen.text, n_sent, std::string::npos);
            c.tokens.assign(gen.tokens.begin() + n_sent, gen.tokens.end());
            n_sent = gen.size();
            emit(j, c, true);
        }

        const bool stopped = hit_eos || hit_stop;
        std::string finish_reason = stopped ? "stop" : "length";
        if (stopped && j.api == api_t::chat && !j.chat->chat_msg.tool_calls.empty()) finish_reason = "tool_calls";

        // after a stop string, the tokens past it were generated but are not output
        int n_out = (int) g.out.size();
        if (hit_stop) {
            n_out = 0;
            for (llama_token t : gen.tokens) n_out += t != LLAMA_TOKEN_NULL;
        }
        uint64_t hash = 0;   // llama-specexec-hybrid --bench's "out" hash, to compare runs token for token
        for (int32_t t : g.out) hash = mix64(hash ^ (uint64_t) (uint32_t) t);
        char hash_hex[17];
        snprintf(hash_hex, sizeof(hash_hex), "%016llx", (unsigned long long) hash);
        const double gen_ms = g.t_gen * 1e3, prefill_ms = g.t_prefill * 1e3;
        const int steps = std::max(1, g.steps);
        const json timings = {
            // as llama-server: prompt_n tokens were prefilled, cache_n came from a prefix checkpoint
            {"prompt_n", (int) j.prompt.size() - g.n_reused},
            {"cache_n", g.n_reused},
            {"prompt_ms", prefill_ms},
            {"prompt_per_second", (j.prompt.size() - g.n_reused) / std::max(1e-9, g.t_prefill)},
            {"predicted_n", n_out},
            {"predicted_ms", gen_ms},
            {"predicted_per_second", n_out / std::max(1e-9, g.t_gen)},
            // llama-server's draft counters, defined so that predicted_n - draft_n_accepted is the
            // number of target forwards (scripts/server_bench.py's steps)
            {"draft_n", g.n_expanded},
            {"draft_n_accepted", std::max(0, n_out - g.steps)},
            {"steps", g.steps},
            {"accepted_per_step", g.accepted / (double) steps},
            {"draft_ms_per_step", g.t_draft * 1e3 / steps},
            {"target_ms_per_step", g.t_target * 1e3 / steps},
            {"tree_rows_per_step", g.n_tree_rows / (double) steps},
            {"draft_fwd_per_step", g.n_draft_fwd / (double) steps},
            {"context_full", g.context_full},
            {"seed", j.seed},
            {"out_hash", hash_hex},
        };
        const json usage = {
            {"prompt_tokens", (int) j.prompt.size()},
            {"prompt_tokens_details", {{"cached_tokens", g.n_reused}}},
            {"completion_tokens", n_out},
            {"total_tokens", (int) j.prompt.size() + n_out},
        };
        fprintf(stderr, "req %s: %zu prompt (%d reused), %d tok, prefill %.2f s, %.2f tok/s, %d steps, %.2f acc/step, %s\n",
                j.id.c_str(), j.prompt.size(), g.n_reused, n_out, g.t_prefill, n_out / std::max(1e-9, g.t_gen), g.steps,
                g.accepted / (double) steps, finish_reason.c_str());

        if (j.stream) {
            json last;
            if (j.api == api_t::chat) {
                last = chat_chunk(j, json::object(), finish_reason);
            } else {
                last = text_chunk(j, "", finish_reason);
            }
            if (j.api == api_t::completion) {
                last["tokens_predicted"] = n_out;
                last["tokens_evaluated"] = (int) j.prompt.size();
                last["timings"] = timings;
                j.push(format_oai_sse(last));
            } else {
                if (j.include_usage) {
                    j.push(format_oai_sse(last));
                    last = chunk_base(j, j.api == api_t::chat ? "chat.completion.chunk" : "text_completion");
                    last["choices"] = json::array();
                    last["usage"] = usage;
                }
                last["timings"] = timings;
                j.push(format_oai_sse(last));
                j.push("data: [DONE]\n\n");
            }
            j.finish();
            return;
        }

        json r;
        if (j.api == api_t::chat) {
            common_chat_msg msg = j.chat->chat_msg;
            if (msg.empty()) { msg.role = "assistant"; msg.content = gen.text; }
            r = chunk_base(j, "chat.completion");
            r["choices"] = json::array({json{{"index", 0}, {"message", msg.to_json_oaicompat()}, {"finish_reason", finish_reason}}});
            r["usage"] = usage;
        } else if (j.api == api_t::completions_oai) {
            r = chunk_base(j, "text_completion");
            r["choices"] = json::array({json{{"index", 0}, {"text", gen.text}, {"logprobs", nullptr}, {"finish_reason", finish_reason}}});
            r["usage"] = usage;
        } else {
            r = {{"content", gen.text}, {"stop", true}, {"tokens_predicted", n_out}, {"tokens_evaluated", (int) j.prompt.size()},
                 {"stop_type", hit_stop ? "word" : hit_eos ? "eos" : "limit"}};
            if (j.return_tokens) r["tokens"] = g.out;
        }
        r["timings"] = timings;
        j.finish(std::move(r));
    }
};

struct job_res_t : server_http_res {
    job_ptr job;
    void on_complete() override {
        // the client went away, or the response is complete; either way the job has no reader
        if (job && !job->done) job->cancelled = true;
    }
};

static server_http_res_ptr error_res(const std::string & msg, error_type type) {
    auto res = std::make_unique<server_http_res>();
    json e = format_error_response(msg, type);
    res->status = json_value(e, "code", 500);
    res->data = safe_json_to_str(json{{"error", e}});
    return res;
}

static server_http_res_ptr ok_res(const json & data) {
    auto res = std::make_unique<server_http_res>();
    res->data = safe_json_to_str(data);
    return res;
}

static uint64_t random_seed() {
    static std::mutex m;
    static std::mt19937 rng{std::random_device{}()};
    std::lock_guard<std::mutex> lk(m);
    return rng();
}

// the engine's gen_params from an OpenAI or llama-server style body; the server's flags are the defaults
static gen_params request_params(const engine_t & eng, const server_args_t & sa, const json & b, int usable_ctx, uint64_t & seed) {
    gen_params p = eng.defaults;
    p.n_gen = usable_ctx;                  // no limit: run until EOS, a stop string or the context
    for (const char * k : {"max_completion_tokens", "max_tokens", "n_predict"}) {
        if (b.contains(k) && b.at(k).is_number_integer() && b.at(k).get<int>() >= 0) p.n_gen = b.at(k).get<int>();
    }
    if (p.n_gen == 0) throw std::invalid_argument("max_tokens must be at least 1");
    p.temp  = json_value(b, "temperature", p.temp);
    p.top_k = json_value(b, "top_k", p.top_k);
    p.top_p = json_value(b, "top_p", p.top_p);
    if (p.temp > 0) {
        p.draft_temp = sa.draft_temp_sampled;
        // a sampled request with no candidate count of its own takes the server's
        if (!b.contains("top_k") || b.at("top_k").is_null()) p.top_k = eng.defaults.temp > 0 && eng.defaults.top_k > 0 ? eng.defaults.top_k : sa.sampled_top_k;
        if (!b.contains("top_p") || b.at("top_p").is_null()) p.top_p = eng.defaults.temp > 0 ? eng.defaults.top_p : sa.sampled_top_p;
    }
    // engine knobs, not part of the OpenAI API
    p.draft_temp = json_value(b, "draft_temp", p.draft_temp);
    p.min_gain   = json_value(b, "min_gain", p.min_gain);
    if (b.contains("seed") && b.at("seed").is_number_integer() && b.at("seed").get<int64_t>() >= 0) {
        seed = b.at("seed").get<uint64_t>();
    } else {
        seed = random_seed();
    }
    p.seed = seed;
    const std::string err = eng.check(p);
    if (!err.empty()) throw std::invalid_argument(err);
    return p;
}

static std::vector<std::string> request_stops(const json & b) {
    std::vector<std::string> stops;
    if (b.contains("stop")) {
        const json & s = b.at("stop");
        if (s.is_string()) stops.push_back(s.get<std::string>());
        else if (s.is_array()) for (const auto & x : s) if (x.is_string() && !x.get<std::string>().empty()) stops.push_back(x.get<std::string>());
    }
    return stops;
}

static server_http_res_ptr respond(server_t & srv, const job_ptr & j, const server_http_req & req) {
    srv.submit(j);
    if (!j->stream) {
        std::unique_lock<std::mutex> lk(j->m);
        while (!j->done) {
            j->cv.wait_for(lk, std::chrono::milliseconds(100));
            if (!j->done && req.should_stop()) {
                j->cancelled = true;
            }
        }
        auto res = std::make_unique<server_http_res>();
        res->status = j->status;
        res->data = safe_json_to_str(j->result);
        return res;
    }
    auto res = std::make_unique<job_res_t>();
    res->job = j;
    res->content_type = "text/event-stream";
    res->next = [jw = std::weak_ptr<job_t>(j), &req](std::string & out) -> bool {
        auto j = jw.lock();
        if (!j) return false;
        std::unique_lock<std::mutex> lk(j->m);
        const auto t0 = std::chrono::steady_clock::now();
        while (j->chunks.empty() && !j->done) {
            j->cv.wait_for(lk, std::chrono::milliseconds(100));
            if (req.should_stop()) { j->cancelled = true; return false; }
            // a request waiting in the queue still shows the client it is alive
            if (j->chunks.empty() && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) { out = ":\n\n"; return true; }
        }
        while (!j->chunks.empty()) {
            out += j->chunks.front();
            j->chunks.pop_front();
        }
        // everything is drained, so once the worker is done this call carries the last events
        return !j->done;
    };
    return res;
}

int main(int argc, char ** argv) {
    // SIGINT/SIGTERM are blocked in every thread (set before any is created, so they inherit it) and
    // taken by one thread with sigwait, where stopping the server is ordinary code; a signal
    // handler that locks a mutex or stops httplib can deadlock against the thread it interrupted
    sigset_t stop_sigs;
    sigemptyset(&stop_sigs);
    sigaddset(&stop_sigs, SIGINT);
    sigaddset(&stop_sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &stop_sigs, nullptr);
    std::function<void()> shutdown;   // set once the server runs; before that a signal exits at once
    std::mutex shutdown_m;
    std::thread([&] {
        int sig = 0;
        sigwait(&stop_sigs, &sig);
        {
            std::lock_guard<std::mutex> lk(shutdown_m);
            if (!shutdown) _exit(1);
            fprintf(stderr, "signal %d: shutting down (again to exit at once)\n", sig);
            shutdown();
        }
        sigwait(&stop_sigs, &sig);
        _exit(1);
    }).detach();

    server_args_t sa;
    sa.http.port = 8080;
    sa.http.ui = false;
    args_t defaults;
    defaults.type_k = defaults.type_v = "q8_0";   // served contexts are long: q8_0 holds about twice the tokens of f16
    ddtree_opts_t dd;
    args_t args = parse(argc, argv, [&](const std::string & s, const std::function<std::string()> & next) {
        if (ddtree_arg(dd, s, next)) return true;
        if      (s == "--host")                     sa.http.hostnames = {next()};
        else if (s == "--port")                     sa.http.port = std::stoi(next());
        else if (s == "--api-key")                  sa.http.api_keys.push_back(next());
        else if (s == "--alias")                    sa.alias = next();
        else if (s == "--threads-http")             sa.http.n_threads_http = std::stoi(next());
        else if (s == "--default-reasoning-effort") sa.reasoning_effort = next();
        else if (s == "--draft-temp-sampled")       sa.draft_temp_sampled = std::stof(next());
        else if (s == "--chat-template-file")       sa.chat_template_file = next();
        else if (s == "--log-requests")             sa.log_requests = next();
        else if (s == "--sampled-top-k")            sa.sampled_top_k = std::stoi(next());
        else if (s == "--sampled-top-p")            sa.sampled_top_p = std::stof(next());
        else return false;
        return true;
    }, defaults);
    // greedy and sampled requests share the process
    args.sampling = true;
    // agents resend the whole conversation each turn: resume from the longest checkpointed prefix
    bool prefix_cache_set = false;
    for (int i = 1; i < argc; ++i) prefix_cache_set |= std::string(argv[i]) == "--prefix-cache";
    if (!prefix_cache_set) args.prefix_cache = 8;

    server_http_context http;
    if (!http.init(sa.http)) DIE("cannot initialize the HTTP server");

    engine_t eng;
    dflash_t df;
    server_t srv(eng, sa);

    auto wrap = [](auto fn) {
        return [fn](const server_http_req & req) -> server_http_res_ptr {
            try {
                return fn(req);
            } catch (const std::invalid_argument & e) {
                return error_res(e.what(), ERROR_TYPE_INVALID_REQUEST);
            } catch (const common_json_error & e) {
                return error_res(std::string("bad JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            } catch (const std::exception & e) {
                return error_res(e.what(), ERROR_TYPE_SERVER);
            }
        };
    };

    const auto health = wrap([&](const server_http_req &) {
        return ok_res({{"status", "ok"}, {"busy", srv.busy.load()}, {"queued", srv.queued()}, {"served", srv.n_served.load()}});
    });
    http.get("/health", health);
    http.get("/v1/health", health);

    const auto models = wrap([&](const server_http_req &) {
        return ok_res({{"object", "list"}, {"data", json::array({json{
            {"id", sa.alias}, {"object", "model"}, {"created", std::time(nullptr)}, {"owned_by", "specexec"},
            {"meta", {{"n_ctx", eng.mem.n_ctx}, {"usable_ctx", srv.usable_ctx}}}}})}});
    });
    http.get("/models", models);
    http.get("/v1/models", models);

    const auto props = wrap([&](const server_http_req &) {
        return ok_res({{"model_alias", sa.alias}, {"n_ctx", eng.mem.n_ctx}, {"usable_ctx", srv.usable_ctx},
                       {"chat_template", common_chat_templates_source(srv.chat_params.tmpls.get(), "")},
                       {"default_generation_settings", {{"temperature", eng.defaults.temp}, {"top_k", eng.defaults.top_k},
                                                        {"top_p", eng.defaults.top_p}, {"draft_temp", eng.defaults.draft_temp},
                                                        {"draft_temp_sampled", sa.draft_temp_sampled}, {"min_gain", eng.defaults.min_gain}}}});
    });
    http.get("/props", props);

    std::mutex log_m;
    auto log_request = [&](const std::string & path, const std::string & body) {
        if (sa.log_requests.empty()) return;
        std::lock_guard<std::mutex> lk(log_m);
        std::ofstream f(sa.log_requests, std::ios::app);
        f << safe_json_to_str(json{{"time", std::time(nullptr)}, {"path", path}, {"body", json::parse(body)}}) << "\n";
    };

    // the prompt a chat request renders to, and its parser session
    auto chat_prompt = [&](json body, common_chat_session & session) {
        if (!sa.reasoning_effort.empty() && !body.contains("reasoning_effort")) body["reasoning_effort"] = sa.reasoning_effort;
        // Qwen3.8's template knows xhigh, medium and low (and "none" turns thinking off); clients such
        // as Pi also send OpenAI's other levels, which go to the nearest one the template has
        if (body.contains("reasoning_effort") && body.at("reasoning_effort").is_string()) {
            static const std::map<std::string, std::string> nearest = {
                {"minimal", "low"}, {"high", "xhigh"}, {"max", "xhigh"}, {"off", "none"}};
            auto it = nearest.find(body.at("reasoning_effort").get<std::string>());
            if (it != nearest.end()) body["reasoning_effort"] = it->second;
        }
        // tool_choice "none": nothing enforces it until grammar-constrained decoding, and a model shown
        // the tools still writes calls (as raw text in content), so the tools leave the prompt instead
        if (json_value(body, "tool_choice", std::string()) == "none") {
            body.erase("tools");
            body.erase("tool_choice");
        }
        std::vector<raw_buffer> files;
        json lp;
        try {
            lp = oaicompat_chat_params_parse(eng.vocab, body, srv.chat_params, files, session);
        } catch (const std::invalid_argument &) {
            throw;
        } catch (const std::exception & e) {
            // the template's raise_exception() and malformed messages are the request's fault
            throw std::invalid_argument(e.what());
        }
        if (!files.empty()) throw std::invalid_argument("this server takes text only");
        return lp;
    };

    auto check_ctx = [&](const std::vector<llama_token> & prompt) {
        if (prompt.empty()) throw std::invalid_argument("empty prompt");
        if ((int) prompt.size() >= srv.usable_ctx) {
            throw std::invalid_argument("the prompt is " + std::to_string(prompt.size()) + " tokens; this server's usable context is " +
                                        std::to_string(srv.usable_ctx) + " (n_ctx " + std::to_string(eng.mem.n_ctx) + " minus the draft tree)");
        }
    };

    auto chat = wrap([&](const server_http_req & req) {
        json body = json::parse(req.body);
        log_request(req.path, req.body);
        auto j = std::make_shared<job_t>();
        common_chat_session session;
        json lp = chat_prompt(body, session);
        j->api = api_t::chat;
        j->id = gen_chatcmplid();
        j->model = json_value(body, "model", sa.alias);
        j->stream = json_value(body, "stream", false);
        j->include_usage = j->stream && json_value(json_value(body, "stream_options", json::object()), "include_usage", false);
        j->continuous_usage = j->stream && (json_value(json_value(body, "stream_options", json::object()), "continuous_usage_stats", false) ||
                                            json_value(body, "timings_per_token", false));
        j->prompt = tokenize(eng.vocab, lp.at("prompt").get<std::string>(), true);
        check_ctx(j->prompt);
        j->p = request_params(eng, sa, body, srv.usable_ctx, j->seed);
        j->stops = request_stops(lp);
        for (const auto & s : session.additional_stops()) j->stops.push_back(s);
        j->chat = std::make_unique<task_result_state>(std::move(session));
        return respond(srv, j, req);
    });
    http.post("/chat/completions", chat);
    http.post("/v1/chat/completions", chat);

    auto completion = [&](api_t api) {
        return wrap([&, api](const server_http_req & req) {
            json body = json::parse(req.body);
            log_request(req.path, req.body);
            auto j = std::make_shared<job_t>();
            j->api = api;
            j->id = "cmpl-" + random_string();
            j->model = json_value(body, "model", sa.alias);
            j->stream = json_value(body, "stream", false);
            j->include_usage = j->stream && json_value(json_value(body, "stream_options", json::object()), "include_usage", false);
            j->continuous_usage = j->stream && (json_value(json_value(body, "stream_options", json::object()), "continuous_usage_stats", false) ||
                                                json_value(body, "timings_per_token", false));
            if (!body.contains("prompt")) throw std::invalid_argument("'prompt' is required");
            const json & pr = body.at("prompt");
            if (pr.is_string()) {
                j->prompt = tokenize(eng.vocab, pr.get<std::string>(), true);
            } else if (pr.is_array() && !pr.empty() && pr[0].is_number_integer()) {
                j->prompt = pr.get<std::vector<llama_token>>();
            } else {
                throw std::invalid_argument("'prompt' must be a string or an array of token ids");
            }
            check_ctx(j->prompt);
            j->p = request_params(eng, sa, body, srv.usable_ctx, j->seed);
            j->stops = request_stops(body);
            j->return_tokens = json_value(body, "return_tokens", false);
            return respond(srv, j, req);
        });
    };
    http.post("/completions", completion(api_t::completions_oai));
    http.post("/v1/completions", completion(api_t::completions_oai));
    http.post("/completion", completion(api_t::completion));

    http.post("/tokenize", wrap([&](const server_http_req & req) {
        json body = json::parse(req.body);
        const auto toks = tokenize(eng.vocab, json_value(body, "content", std::string()), json_value(body, "add_special", false));
        if (!json_value(body, "with_pieces", false)) return ok_res({{"tokens", toks}});
        json arr = json::array();
        for (auto t : toks) arr.push_back({{"id", t}, {"piece", piece(eng.vocab, t)}});
        return ok_res({{"tokens", arr}});
    }));
    http.post("/detokenize", wrap([&](const server_http_req & req) {
        json body = json::parse(req.body);
        std::string text;
        for (auto t : json_value(body, "tokens", std::vector<llama_token>())) text += piece(eng.vocab, t);
        return ok_res({{"content", text}});
    }));
    http.post("/apply-template", wrap([&](const server_http_req & req) {
        common_chat_session session;
        json lp = chat_prompt(json::parse(req.body), session);
        return ok_res({{"prompt", lp.at("prompt")}, {"n_tokens", tokenize(eng.vocab, lp.at("prompt").get<std::string>(), true).size()},
                       {"stops", session.additional_stops()}});
    }));

    // the port answers 503 "loading" until the engine is warm
    if (!http.start()) DIE("cannot start the HTTP server");
    for (const auto & a : http.listening_addresses) fprintf(stderr, "listening on %s (loading)\n", a.c_str());

    if (!dd.path.empty()) ddtree_prepare(eng, args, df, dd);
    eng.load(args);
    if (!dd.path.empty()) ddtree_attach(eng, df, dd);
    if (!eng.drf) DIE("this binary serves generations; --kl-base and other analysis modes are for llama-specexec-hybrid");

    {
        std::string tmpl_src;
        if (!sa.chat_template_file.empty()) {
            std::ifstream f(sa.chat_template_file);
            if (!f) DIE("cannot read %s", sa.chat_template_file.c_str());
            tmpl_src.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        auto tmpls = common_chat_templates_init(eng.target.lm, tmpl_src);
        const bool thinking = common_chat_templates_support_enable_thinking(tmpls.get());
        srv.chat_params = {
            /* use_jinja             */ true,
            /* prefill_assistant     */ true,
            /* reasoning_format      */ COMMON_REASONING_FORMAT_DEEPSEEK,
            /* chat_template_kwargs  */ {},
            /* tmpls                 */ std::move(tmpls),
            /* allow_image           */ false,
            /* allow_audio           */ false,
            /* allow_video           */ false,
            /* enable_thinking       */ thinking,
            /* reasoning_budget      */ -1,
            /* reasoning_budget_msg  */ "",
            /* media_path            */ "",
            /* force_pure_content    */ false,
        };
    }
    srv.usable_ctx = eng.mem.n_ctx - (std::max(args.tree_rows(), (args.depth - 1) * eng.drf->rows_per_level()) + 2);

    std::thread worker([&] { srv.worker(); });
    http.is_ready = true;
    fprintf(stderr, "ready: model %s, n_ctx %d, usable context %d\n", sa.alias.c_str(), eng.mem.n_ctx, srv.usable_ctx);

    {
        std::lock_guard<std::mutex> lk(shutdown_m);
        shutdown = [&] {
            {
                std::lock_guard<std::mutex> lk(srv.qm);
                srv.quit = true;
                srv.qcv.notify_all();
            }
            http.stop();
        };
    }

    http.join();
    {
        std::lock_guard<std::mutex> lk(srv.qm);
        srv.quit = true;
        srv.qcv.notify_all();
    }
    worker.join();
    return 0;
}
