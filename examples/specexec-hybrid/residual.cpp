// What a low-bit draft is missing from the full model, quantized: for every matrix the
// specexec-hybrid engine streams, R = W_ref - deq(W_draft), quantized with an importance matrix.
// The engine can then keep the draft in VRAM and stream only R for verification, computing
// W_draft x + R x: the verified model is draft + Q(R), not the reference's own low-bit quant.
//
//   llama-residual --ref model-bf16.gguf --draft draft-Q2_K.gguf --imatrix imatrix.gguf \
//       [--cmp model-Q4_K_M.gguf] [--types q2_k,q3_k] [--head] \
//       [--out residual.gguf --out-type q2_k]
//
// Reports, over those matrices, the imatrix-weighted squared error relative to the weights'
// own weighted norm, sum_rc w_c (W - W_hat)^2 / sum_rc w_c W^2 with w_c the mean squared input
// of column c: for the draft alone, for --cmp (a usual quant of the reference), and for
// draft + Q(R) with each residual type, with the bytes each would stream. --out writes a model
// file shaped like --cmp with those matrices replaced by Q(R) of --out-type.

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
#include <regex>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define DIE(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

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
        if (t->type == GGML_TYPE_F32) memcpy(f.data(), b.data(), b.size());
        else if (!tt->to_float) DIE("cannot dequantize %s (%s)", name.c_str(), ggml_type_name(t->type));
        else tt->to_float(b.data(), f.data(), (int64_t) f.size());
        return f;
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
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    const int64_t per = (nrows + nt - 1) / nt;
    for (int k = 0; k < nt; ++k) {
        const int64_t r0 = k * per, r1 = std::min(nrows, r0 + per);
        if (r0 >= r1) break;
        th.emplace_back([&, r0, r1] {
            ggml_quantize_chunk(type, src.data(), dst.data(), r0 * n_per_row, r1 - r0, n_per_row, imat);
        });
    }
    for (auto & t : th) t.join();
    return dst;
}

static double werr(const std::vector<float> & a, const std::vector<float> & b, const std::vector<float> & w, int64_t n_per_row) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (b.empty() ? 0.0 : (double) b[i]);
        e += w[i % n_per_row] * d * d;
    }
    return e;
}

int main(int argc, char ** argv) {
    std::string ref_p, draft_p, cmp_p, imat_p, out_p, types_s = "q2_k,q3_k", out_type_s = "q2_k", head_type_s;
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
        else if (s == "--n-layer")  n_layer = std::stoi(next());
        else DIE("unknown argument %s", s.c_str());
    }
    if (ref_p.empty() || draft_p.empty() || imat_p.empty()) DIE("usage: %s --ref ref.gguf --draft draft.gguf --imatrix imatrix.gguf [--cmp q.gguf] [--types a,b] [--head] [--out r.gguf --out-type t]", argv[0]);
    if (!out_p.empty() && cmp_p.empty()) DIE("--out needs --cmp (the model file it is shaped like)");

    std::vector<ggml_type> types;
    for (size_t p = 0; p <= types_s.size();) {
        size_t q = types_s.find(',', p);
        if (q == std::string::npos) q = types_s.size();
        if (q > p) types.push_back(type_by_name(types_s.substr(p, q - p)));
        p = q + 1;
    }
    const ggml_type out_type = type_by_name(out_type_s);
    for (ggml_type t : types) ggml_quantize_init(t);
    ggml_quantize_init(out_type);
    const ggml_type head_type = head_type_s.empty() ? out_type : type_by_name(head_type_s);
    ggml_quantize_init(head_type);
    std::map<std::string, ggml_type> out_types;

    gfile ref, draft, cmp;
    ref.open(ref_p);
    draft.open(draft_p);
    if (!cmp_p.empty()) cmp.open(cmp_p);

    common_imatrix im;
    if (!common_imatrix_load(imat_p, im)) DIE("cannot load %s", imat_p.c_str());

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
    for (size_t k = 0; k < names.size(); ++k) {
        const std::string & n = names[k];
        const ggml_tensor * td = draft.get(n), * tr = ref.get(n);
        if (!tr || !ggml_are_same_shape(td, tr)) DIE("%s: missing or differently shaped in --ref", n.c_str());
        const int64_t ne0 = td->ne[0];
        std::vector<float> w(ne0, 1.0f);
        const float * imat = nullptr;
        auto it = im.entries.find(n);
        if (it != im.entries.end() && !it->second.counts.empty() && it->second.counts[0] > 0 && (int64_t) it->second.sums.size() == ne0) {
            for (int64_t c = 0; c < ne0; ++c) w[c] = it->second.sums[c] / it->second.counts[0];
            imat = w.data();
        } else {
            fprintf(stderr, "  %s: no imatrix data, unweighted\n", n.c_str());
        }

        std::vector<float> W = ref.f32(n), D = draft.f32(n);
        std::vector<float> R(W.size());
        for (size_t i = 0; i < W.size(); ++i) R[i] = W[i] - D[i];

        std::string kind = n.substr(n.find('.', 4) + 1);
        acc_t & a = by_kind[kind];
        init(a); init(total);
        const double nrm = werr(W, {}, w, ne0), ed = werr(R, {}, w, ne0);
        a.norm += nrm; total.norm += nrm;
        a.draft += ed; total.draft += ed;
        if (!cmp_p.empty()) {
            const double ec = werr(W, cmp.f32(n), w, ne0), cb = (double) ggml_nbytes(cmp.get(n));
            a.cmp += ec; total.cmp += ec; a.cmp_bytes += cb; total.cmp_bytes += cb;
        }
        for (size_t j = 0; j < types.size(); ++j) {
            std::vector<uint8_t> q = quantize(types[j], R, ne0, imat);
            std::vector<float> dq(R.size());
            ggml_get_type_traits(types[j])->to_float(q.data(), dq.data(), (int64_t) dq.size());
            const double e = werr(R, dq, w, ne0);
            a.res[j] += e; total.res[j] += e;
            a.bytes[j] += q.size(); total.bytes[j] += q.size();
            if (!out_p.empty() && types[j] == out_type && n != "output.weight") { out_data[n] = std::move(q); out_types[n] = out_type; }
        }
        if (!out_p.empty() && !out_data.count(n)) {
            const ggml_type ot = n == "output.weight" ? head_type : out_type;
            out_data[n] = quantize(ot, R, ne0, imat); out_types[n] = ot;
        }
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

    if (!out_p.empty()) {
        // the --cmp file with the residual in place of each streamed matrix
        gguf_context * og = gguf_init_empty();
        gguf_set_kv(og, cmp.g);
        ggml_init_params ip = { ggml_tensor_overhead() * (gguf_get_n_tensors(cmp.g) + 1), nullptr, true };
        ggml_context * oc = ggml_init(ip);
        std::vector<std::string> order;
        for (int64_t i = 0; i < gguf_get_n_tensors(cmp.g); ++i) {
            const std::string n = gguf_get_tensor_name(cmp.g, i);
            const ggml_tensor * t = cmp.get(n);
            ggml_tensor * o = ggml_new_tensor(oc, out_data.count(n) ? out_types[n] : t->type, ggml_n_dims(t), t->ne);
            ggml_set_name(o, n.c_str());
            gguf_add_tensor(og, o);
            order.push_back(n);
        }
        FILE * f = fopen(out_p.c_str(), "wb");
        if (!f) DIE("cannot write %s", out_p.c_str());
        std::vector<uint8_t> meta(gguf_get_meta_size(og));
        gguf_get_meta_data(og, meta.data());
        fwrite(meta.data(), 1, meta.size(), f);
        const size_t align = gguf_get_alignment(og);
        std::vector<uint8_t> pad(align, 0);
        for (const std::string & n : order) {
            std::vector<uint8_t> b = out_data.count(n) ? std::move(out_data[n]) : cmp.raw(n);
            fwrite(b.data(), 1, b.size(), f);
            fwrite(pad.data(), 1, GGML_PAD(b.size(), align) - b.size(), f);
        }
        fclose(f);
        fprintf(stderr, "wrote %s\n", out_p.c_str());
    }
    return 0;
}
