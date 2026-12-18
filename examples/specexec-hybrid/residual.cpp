// What a low-bit draft is missing from the full model, quantized: for every matrix the
// specexec-hybrid engine streams, R = W_ref - deq(W_draft), quantized with an importance matrix.
// The engine can then keep the draft in VRAM and stream only R for verification, computing
// W_draft x + R x: the verified model is draft + Q(R), not the reference's own low-bit quant.
//
//   llama-residual --ref model-bf16.gguf --draft draft-Q2_K.gguf --imatrix imatrix.gguf \
//       [--cmp model-Q4_K_M.gguf] [--types q2_k,q3_k] [--head] \
//       [--out residual.gguf --out-type q2_k] [--tensor-type REGEX=TYPE ...] [--per-tensor errors.tsv]
//   llama-residual --ref model-bf16.gguf --draft draft.gguf --imatrix imatrix.gguf \
//       --tensor-type REGEX=TYPE ... --draft-mix draft-mixed.gguf
//   llama-residual --draft base.gguf --splice-from other.gguf --tensor-type REGEX=copy ... --splice-out out.gguf
//   llama-residual --draft draft.gguf --merge residual.gguf [--head] [--shared REGEX] --out-type q8_0 --merge-out target.gguf
//
// Reports, over those matrices, the imatrix-weighted squared error relative to the weights'
// own weighted norm, sum_rc w_c (W - W_hat)^2 / sum_rc w_c W^2 with w_c the mean squared input
// of column c: for the draft alone, for --cmp (a usual quant of the reference), and for
// draft + Q(R) with each residual type, with the bytes each would stream. --out writes a model
// file shaped like --cmp with those matrices replaced by Q(R) of --out-type, or of the type of the first
// --tensor-type whose regex matches the whole tensor name (mixed precision). --per-tensor writes every matrix's
// errors and bytes for each --types entry, the input to an allocation search. --draft-mix writes the --draft file
// with each tensor that a --tensor-type matches re-quantized from --ref (with the imatrix) and nothing else done.
// --splice-out writes the --draft file (any GGUF) with the tensors the regexes match copied raw from --splice-from
// (same shapes, any types): mixes of already-quantized files without quantizing anything.
// --merge-out writes the target the engine verifies with (--residual [--residual-head] [--residual-shared]) as one
// plain model: the --merge file with each streamed matrix (and the head with --head) replaced by deq(draft) + deq(R)
// quantized to --out-type, the --shared ones by the draft's alone; stock llama.cpp then runs the target unchanged.
// --ref may be the first shard of a split GGUF (name-00001-of-0000N.gguf): the other shards are opened too.

#include "ggml.h"
#include "gguf.h"
#include "imatrix-loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <strings.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <regex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

// fn(r0, r1) over [0, nrows) in contiguous ranges, one per hardware thread
template <typename F> static void parallel_rows(int64_t nrows, F fn) {
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    const int64_t per = (nrows + nt - 1) / nt;
    std::vector<std::thread> th;
    for (int k = 0; k < nt; ++k) {
        const int64_t r0 = k * per, r1 = std::min(nrows, r0 + per);
        if (r0 >= r1) break;
        th.emplace_back(fn, r0, r1);
    }
    for (auto & x : th) x.join();
}

struct gfile {
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    int fd = -1;
    size_t data_off = 0;

    void open(const std::string & path) {
        gguf_init_params ip = { true, &meta };
        g = gguf_init_from_file(path.c_str(), ip);
        if (!g) DIE("cannot read %s", path.c_str());
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) DIE("cannot open %s", path.c_str());
        data_off = gguf_get_data_offset(g);
    }
    ggml_tensor * get(const std::string & name) const { return ggml_get_tensor(meta, name.c_str()); }
    std::vector<uint8_t> raw(const std::string & name) const {
        const int64_t i = gguf_find_tensor(g, name.c_str());
        if (i < 0) DIE("no tensor %s", name.c_str());
        std::vector<uint8_t> b(ggml_nbytes(get(name)));
        size_t done = 0;
        const size_t off = data_off + gguf_get_tensor_offset(g, i);
        while (done < b.size()) {
            const ssize_t n = pread(fd, b.data() + done, b.size() - done, off + done);
            if (n <= 0) DIE("read failed for %s", name.c_str());
            done += n;
        }
        return b;
    }
    std::vector<float> f32(const std::string & name) const {
        const ggml_tensor * t = get(name);
        std::vector<uint8_t> b = raw(name);
        std::vector<float> f(ggml_nelements(t));
        const auto * tt = ggml_get_type_traits(t->type);
        if (t->type == GGML_TYPE_F32) { memcpy(f.data(), b.data(), b.size()); return f; }
        if (!tt->to_float) DIE("cannot dequantize %s (%s)", name.c_str(), ggml_type_name(t->type));
        // by rows over threads: trellis types decode slowly, and one thread left most of the box idle
        const int64_t ne0 = t->ne[0], nrows = ggml_nelements(t) / ne0;
        const size_t rs = ggml_row_size(t->type, ne0);
        parallel_rows(nrows, [&](int64_t r0, int64_t r1) {
            tt->to_float(b.data() + r0 * rs, f.data() + r0 * ne0, (r1 - r0) * ne0);
        });
        return f;
    }
};

// a model split over shards (llama-gguf-split): tensors are looked up in each
struct gshards {
    std::vector<gfile> parts;
    void open(const std::string & path) {
        std::smatch m;
        static const std::regex split("^(.*)-00001-of-([0-9]{5})\\.gguf$");
        if (std::regex_match(path, m, split)) {
            const int n = std::stoi(m[2]);
            parts.resize(n);
            for (int i = 0; i < n; ++i) {
                char suf[32];
                snprintf(suf, sizeof(suf), "-%05d-of-%05d.gguf", i + 1, n);
                parts[i].open(m[1].str() + suf);
            }
        } else {
            parts.resize(1);
            parts[0].open(path);
        }
    }
    const gfile * find(const std::string & name) const {
        for (const auto & p : parts) if (p.get(name)) return &p;
        return nullptr;
    }
    ggml_tensor * get(const std::string & name) const { const gfile * p = find(name); return p ? p->get(name) : nullptr; }
    std::vector<float> f32(const std::string & name) const {
        const gfile * p = find(name);
        if (!p) DIE("no tensor %s in --ref", name.c_str());
        return p->f32(name);
    }
};

static ggml_type type_by_name(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && strcasecmp(s.c_str(), n) == 0) return (ggml_type) t;
    }
    DIE("unknown type %s", s.c_str());
}

// quantizes rows of src with threads; returns the quantized bytes
static std::vector<uint8_t> quantize(ggml_type type, const std::vector<float> & src, int64_t n_per_row, const float * imat) {
    const int64_t nrows = (int64_t) src.size() / n_per_row;
    const size_t row_size = ggml_row_size(type, n_per_row);
    std::vector<uint8_t> dst(row_size * nrows);
    parallel_rows(nrows, [&](int64_t r0, int64_t r1) {
        ggml_quantize_chunk(type, src.data(), dst.data(), r0 * n_per_row, r1 - r0, n_per_row, imat);
    });
    return dst;
}

static double werr(const std::vector<float> & a, const std::vector<float> & b, const std::vector<float> & w, int64_t n_per_row) {
    const int64_t nrows = (int64_t) a.size() / n_per_row;
    std::mutex mu;
    double e = 0;
    parallel_rows(nrows, [&](int64_t r0, int64_t r1) {
        double part = 0;
        for (int64_t i = r0 * n_per_row; i < r1 * n_per_row; ++i) {
            const double d = (double) a[i] - (b.empty() ? 0.0 : (double) b[i]);
            part += w[i % n_per_row] * d * d;
        }
        std::lock_guard<std::mutex> lk(mu);
        e += part;
    });
    return e;
}

// base's metadata and tensors, with the tensors in data (of the types in types_of) in place of base's own
static void write_like(const gfile & base, const std::string & path, std::unordered_map<std::string, std::vector<uint8_t>> & data,
                       std::map<std::string, ggml_type> & types_of) {
    gguf_context * og = gguf_init_empty();
    gguf_set_kv(og, base.g);
    ggml_init_params ip = { ggml_tensor_overhead() * (gguf_get_n_tensors(base.g) + 1), nullptr, true };
    ggml_context * oc = ggml_init(ip);
    std::vector<std::string> order;
    for (int64_t i = 0; i < gguf_get_n_tensors(base.g); ++i) {
        const std::string n = gguf_get_tensor_name(base.g, i);
        const ggml_tensor * t = base.get(n);
        ggml_tensor * o = ggml_new_tensor(oc, data.count(n) ? types_of[n] : t->type, ggml_n_dims(t), t->ne);
        ggml_set_name(o, n.c_str());
        gguf_add_tensor(og, o);
        order.push_back(n);
    }
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) DIE("cannot write %s", path.c_str());
    std::vector<uint8_t> meta(gguf_get_meta_size(og));
    gguf_get_meta_data(og, meta.data());
    fwrite(meta.data(), 1, meta.size(), f);
    const size_t align = gguf_get_alignment(og);
    std::vector<uint8_t> pad(align, 0);
    size_t total = 0;
    for (const std::string & n : order) {
        std::vector<uint8_t> b = data.count(n) ? std::move(data[n]) : base.raw(n);
        fwrite(b.data(), 1, b.size(), f);
        fwrite(pad.data(), 1, GGML_PAD(b.size(), align) - b.size(), f);
        total += b.size();
    }
    fclose(f);
    fprintf(stderr, "wrote %s (%.3f GB of tensors)\n", path.c_str(), total / 1e9);
}

int main(int argc, char ** argv) {
    std::string ref_p, draft_p, cmp_p, imat_p, out_p, types_s = "q2_k,q3_k", out_type_s = "q2_k", head_type_s, per_p, mix_p, splice_from, splice_out;
    std::string merge_p, merge_out, shared_s;
    std::vector<std::pair<std::regex, std::string>> overrides;   // --tensor-type, first match wins
    int sample = 1;   // --sample-rows K: errors from every K-th row only (bytes scaled to the full matrix); no --out
    bool head = false;
    int n_layer = 64;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) DIE("missing value for %s", s.c_str()); return argv[++i]; };
        if      (s == "--ref")      ref_p = next();
        else if (s == "--draft")    draft_p = next();
        else if (s == "--cmp")      cmp_p = next();
        else if (s == "--imatrix")  imat_p = next();
        else if (s == "--types")    types_s = next();
        else if (s == "--out")      out_p = next();
        else if (s == "--out-type") out_type_s = next();
        else if (s == "--head-type") head_type_s = next();   // the lm_head has no imatrix entry, so i-quants cannot quantize it
        else if (s == "--head")     head = true;
        else if (s == "--per-tensor") per_p = next();
        else if (s == "--sample-rows") sample = std::stoi(next());
        else if (s == "--draft-mix") mix_p = next();
        else if (s == "--splice-from") splice_from = next();
        else if (s == "--splice-out") splice_out = next();
        else if (s == "--merge")    merge_p = next();
        else if (s == "--merge-out") merge_out = next();
        else if (s == "--shared")   shared_s = next();
        else if (s == "--tensor-type") {
            const std::string v = next();
            const size_t eq = v.rfind('=');
            if (eq == std::string::npos) DIE("--tensor-type wants REGEX=TYPE, got %s", v.c_str());
            overrides.emplace_back(std::regex(v.substr(0, eq)), v.substr(eq + 1));
        }
        else if (s == "--n-layer")  n_layer = std::stoi(next());
        else DIE("unknown argument %s", s.c_str());
    }
    if (!splice_out.empty() && (draft_p.empty() || splice_from.empty())) DIE("--splice-out needs --draft and --splice-from");
    if (!merge_out.empty()) {
        if (draft_p.empty() || merge_p.empty()) DIE("--merge-out needs --draft and --merge");
        const ggml_type ot = type_by_name(out_type_s);
        ggml_quantize_init(ot);
        gfile base, draft;
        base.open(merge_p);
        draft.open(draft_p);
        const std::regex streamed("^blk\\.([0-9]+)\\.(attn_qkv|attn_gate|ssm_out|ssm_alpha|ssm_beta|attn_q|attn_k|attn_v|attn_output|"
                                  "ffn_up|ffn_down|ffn_gate)\\.weight$");
        const std::regex shared(shared_s.empty() ? std::string("$^") : shared_s);
        std::unordered_map<std::string, std::vector<uint8_t>> data;
        std::map<std::string, ggml_type> types_of;
        int n_sum = 0, n_shared = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(base.g); ++i) {
            const std::string n = gguf_get_tensor_name(base.g, i);
            std::smatch m;
            const bool is_mat = (std::regex_match(n, m, streamed) && std::stoi(m[1]) < n_layer) || (head && n == "output.weight");
            if (!is_mat) continue;
            const ggml_tensor * tb = base.get(n), * td = draft.get(n);
            if (!td || !ggml_are_same_shape(tb, td)) DIE("%s: missing or differently shaped in --draft", n.c_str());
            std::vector<float> f = draft.f32(n);
            if (std::regex_match(n, shared)) ++n_shared;
            else {
                const std::vector<float> r = base.f32(n);
                for (size_t k = 0; k < f.size(); ++k) f[k] += r[k];
                ++n_sum;
            }
            data[n] = quantize(ot, f, tb->ne[0], nullptr);
            types_of[n] = ot;
        }
        fprintf(stderr, "%d matrices draft + residual, %d the draft's alone, as %s\n", n_sum, n_shared, ggml_type_name(ot));
        write_like(base, merge_out, data, types_of);
        return 0;
    }
    if (splice_out.empty() && (ref_p.empty() || draft_p.empty() || imat_p.empty())) DIE("usage: %s --ref ref.gguf --draft draft.gguf --imatrix imatrix.gguf [--cmp q.gguf] [--types a,b] [--head] [--out r.gguf --out-type t]", argv[0]);
    if (sample > 1 && !out_p.empty()) DIE("--sample-rows estimates errors; it cannot write --out");
    if (!out_p.empty() && cmp_p.empty()) DIE("--out needs --cmp (the model file it is shaped like)");

    std::vector<ggml_type> types;
    for (size_t p = 0; p <= types_s.size();) {
        size_t q = types_s.find(',', p);
        if (q == std::string::npos) q = types_s.size();
        if (q > p) types.push_back(type_by_name(types_s.substr(p, q - p)));
        p = q + 1;
    }
    if (!splice_out.empty()) {
        gfile base, from;
        base.open(draft_p);
        from.open(splice_from);
        std::unordered_map<std::string, std::vector<uint8_t>> data;
        std::map<std::string, ggml_type> types_of;
        size_t bytes_in = 0, bytes_out = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(base.g); ++i) {
            const std::string n = gguf_get_tensor_name(base.g, i);
            bool hit = false;
            for (const auto & o : overrides) if (std::regex_match(n, o.first)) { hit = true; break; }
            if (!hit) continue;
            const ggml_tensor * tb = base.get(n), * tf = from.get(n);
            if (!tf || !ggml_are_same_shape(tb, tf)) DIE("%s: missing or differently shaped in --splice-from", n.c_str());
            data[n] = from.raw(n); types_of[n] = tf->type;
            bytes_out += ggml_nbytes(tb); bytes_in += ggml_nbytes(tf);
        }
        fprintf(stderr, "%zu tensors spliced (%.3f GB replaced by %.3f GB)\n", data.size(), bytes_out / 1e9, bytes_in / 1e9);
        write_like(base, splice_out, data, types_of);
        return 0;
    }
    const ggml_type out_type = type_by_name(out_type_s);
    for (ggml_type t : types) ggml_quantize_init(t);
    ggml_quantize_init(out_type);
    const ggml_type head_type = head_type_s.empty() ? out_type : type_by_name(head_type_s);
    ggml_quantize_init(head_type);
    std::map<std::string, ggml_type> out_types;
    std::vector<std::pair<std::regex, ggml_type>> tt;
    for (const auto & [re, ty] : overrides) { tt.emplace_back(re, type_by_name(ty)); ggml_quantize_init(tt.back().second); }
    auto override_type = [&](const std::string & n, ggml_type & t) {
        for (const auto & [re, ty] : tt) if (std::regex_match(n, re)) { t = ty; return true; }
        return false;
    };

    gshards ref;
    gfile draft, cmp;
    ref.open(ref_p);
    draft.open(draft_p);
    if (!cmp_p.empty()) cmp.open(cmp_p);

    common_imatrix im;
    if (!common_imatrix_load(imat_p, im)) DIE("cannot load %s", imat_p.c_str());
    auto imatrix_of = [&](const std::string & n, int64_t ne0, std::vector<float> & w) -> const float * {
        w.assign(ne0, 1.0f);
        auto it = im.entries.find(n);
        if (it != im.entries.end() && !it->second.counts.empty() && it->second.counts[0] > 0 && (int64_t) it->second.sums.size() == ne0) {
            for (int64_t c = 0; c < ne0; ++c) w[c] = it->second.sums[c] / it->second.counts[0];
            return w.data();
        }
        // uniform weights rather than none: the i-quants below 3 bits refuse to quantize without an importance matrix
        fprintf(stderr, "  %s: no imatrix data, uniform weights\n", n.c_str());
        return w.data();
    };

    if (!mix_p.empty()) {
        // the draft with the --tensor-type matches re-quantized from the reference
        if (tt.empty()) DIE("--draft-mix needs --tensor-type");
        std::unordered_map<std::string, std::vector<uint8_t>> data;
        std::map<std::string, ggml_type> types_of;
        size_t n_mix = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(draft.g); ++i) {
            const std::string n = gguf_get_tensor_name(draft.g, i);
            ggml_type ty;
            if (!override_type(n, ty)) continue;
            const ggml_tensor * td = draft.get(n);
            const ggml_tensor * tr = ref.get(n);
            if (!tr || !ggml_are_same_shape(td, tr)) DIE("%s: missing or differently shaped in --ref", n.c_str());
            std::vector<float> w;
            const float * imat = imatrix_of(n, td->ne[0], w);
            data[n] = quantize(ty, ref.f32(n), td->ne[0], imat);
            types_of[n] = ty;
            ++n_mix;
        }
        fprintf(stderr, "%zu tensors re-quantized\n", n_mix);
        write_like(draft, mix_p, data, types_of);
        return 0;
    }

    // the matrices the engine streams (see STREAMED_MATS in specexec-hybrid.cpp)
    const std::regex streamed("^blk\\.([0-9]+)\\.(attn_qkv|attn_gate|ssm_out|ssm_alpha|ssm_beta|attn_q|attn_k|attn_v|attn_output|"
                              "ffn_up|ffn_down|ffn_gate)\\.weight$");
    std::vector<std::string> names;
    for (int64_t i = 0; i < gguf_get_n_tensors(draft.g); ++i) {
        const std::string n = gguf_get_tensor_name(draft.g, i);
        std::smatch m;
        if (std::regex_match(n, m, streamed) && std::stoi(m[1]) < n_layer) names.push_back(n);
        else if (head && n == "output.weight") names.push_back(n);
    }

    struct acc_t { double norm = 0, draft = 0, cmp = 0; std::vector<double> res; double cmp_bytes = 0; std::vector<double> bytes; };
    std::map<std::string, acc_t> by_kind;
    acc_t total;
    auto init = [&](acc_t & a) { if (a.res.empty()) { a.res.assign(types.size(), 0); a.bytes.assign(types.size(), 0); } };
    std::unordered_map<std::string, std::vector<uint8_t>> out_data;

    fprintf(stderr, "%zu matrices\n", names.size());
    FILE * per = nullptr;
    if (!per_p.empty()) {
        per = fopen(per_p.c_str(), "w");
        if (!per) DIE("cannot write %s", per_p.c_str());
        fprintf(per, "name\tkind\tn\tnorm\tdraft_err\tcmp_err\tcmp_bytes");
        for (ggml_type t : types) fprintf(per, "\t%s_err\t%s_bytes", ggml_type_name(t), ggml_type_name(t));
        fputc('\n', per);
    }
    for (size_t k = 0; k < names.size(); ++k) {
        const std::string & n = names[k];
        const ggml_tensor * td = draft.get(n), * tr = ref.get(n);
        if (!tr || !ggml_are_same_shape(td, tr)) DIE("%s: missing or differently shaped in --ref", n.c_str());
        const int64_t ne0 = td->ne[0];
        std::vector<float> w;
        const float * imat = imatrix_of(n, ne0, w);

        std::vector<float> W = ref.f32(n), D = draft.f32(n);
        std::vector<float> C = cmp_p.empty() ? std::vector<float>() : cmp.f32(n);
        if (sample > 1) {
            // every sample-th row: relative errors are means over rows, so a row subset estimates them; the bytes
            // below are scaled back up by the same factor
            auto keep = [&](std::vector<float> & v) {
                if (v.empty()) return;
                const int64_t nr = (int64_t) v.size() / ne0;
                int64_t o = 0;
                for (int64_t r = 0; r < nr; r += sample, ++o) std::copy(v.begin() + r * ne0, v.begin() + (r + 1) * ne0, v.begin() + o * ne0);
                v.resize(o * ne0);
            };
            keep(W); keep(D); keep(C);
        }
        const double scale = (double) ggml_nelements(td) / (double) W.size();
        std::vector<float> R(W.size());
        for (size_t i = 0; i < W.size(); ++i) R[i] = W[i] - D[i];

        std::string kind = n.substr(n.find('.', 4) + 1);
        acc_t & a = by_kind[kind];
        init(a); init(total);
        const double nrm = werr(W, {}, w, ne0) * scale, ed = werr(R, {}, w, ne0) * scale;
        a.norm += nrm; total.norm += nrm;
        a.draft += ed; total.draft += ed;
        double ec = 0, cb = 0;
        if (!cmp_p.empty()) {
            ec = werr(W, C, w, ne0) * scale; cb = (double) ggml_nbytes(cmp.get(n));
            a.cmp += ec; total.cmp += ec; a.cmp_bytes += cb; total.cmp_bytes += cb;
        }
        ggml_type ot = n == "output.weight" ? head_type : out_type;
        override_type(n, ot);
        if (per) fprintf(per, "%s\t%s\t%lld\t%.6e\t%.6e\t%.6e\t%.0f", n.c_str(), kind.c_str(), (long long) R.size(), nrm, ed, ec, cb);
        for (size_t j = 0; j < types.size(); ++j) {
            std::vector<uint8_t> q = quantize(types[j], R, ne0, imat);
            std::vector<float> dq(R.size());
            ggml_get_type_traits(types[j])->to_float(q.data(), dq.data(), (int64_t) dq.size());
            const double e = werr(R, dq, w, ne0) * scale;
            const size_t qb = (size_t) (q.size() * scale + 0.5);
            a.res[j] += e; total.res[j] += e;
            a.bytes[j] += qb; total.bytes[j] += qb;
            if (per) fprintf(per, "\t%.6e\t%zu", e, qb);
            if (!out_p.empty() && types[j] == ot) { out_data[n] = std::move(q); out_types[n] = ot; }
        }
        if (per) { fputc('\n', per); fflush(per); }
        if (!out_p.empty() && !out_data.count(n)) { out_data[n] = quantize(ot, R, ne0, imat); out_types[n] = ot; }
        if ((k + 1) % 50 == 0 || k + 1 == names.size()) fprintf(stderr, "  %zu/%zu\n", k + 1, names.size());
    }

    auto row = [&](const std::string & label, const acc_t & a) {
        printf("%-18s draft %.4f", label.c_str(), a.draft / a.norm);
        if (!cmp_p.empty()) printf(" | cmp %.4f (%.2f GB)", a.cmp / a.norm, a.cmp_bytes / 1e9);
        for (size_t j = 0; j < types.size(); ++j) printf(" | +%s %.4f (%.2f GB)", ggml_type_name(types[j]), a.res[j] / a.norm, a.bytes[j] / 1e9);
        printf("\n");
    };
    printf("relative imatrix-weighted squared error (draft alone | --cmp | draft + quantized residual)\n");
    for (const auto & [kind, a] : by_kind) row(kind, a);
    row("all", total);

    if (per) fclose(per);
    if (!out_p.empty()) write_like(cmp, out_p, out_data, out_types);   // the --cmp file with the residual in place of each streamed matrix
    return 0;
}
