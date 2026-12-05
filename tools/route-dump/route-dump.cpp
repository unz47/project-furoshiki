// furoshiki-route-dump: record per-domain MoE routing statistics with llama.cpp.
//
// For every MoE layer and expert it accumulates, per domain:
//   count    - tokens routed to the expert
//   gate_sum - sum of the final router weights (after renormalisation and scaling)
//   reap_sum - sum of ||w * f_j(x)||_2  (REAP numerator)     [only with --with-norms]
// from the graph tensors ffn_moe_topk-N, ffn_moe_weights_{norm,scaled}-N and
// ffn_moe_weighted-N. Works for any llama.cpp MoE architecture that uses
// build_moe_ffn (Ergo, DeepSeek, GLM, Qwen-MoE, ...).
//
// usage:
//   furoshiki-route-dump -m model.gguf -c 2048 \
//       --domain ja=calib-ja.txt --domain code=calib-code.txt --domain en=calib-en.txt \
//       --max-tokens 500000 [--with-norms] --out routes.frst [any llama.cpp args]
//
// Then: furoshiki stats-import routes.frst --out stats.npz

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct domain_acc {
    std::string name;
    std::string path;
    std::vector<double> count;     // [n_layer * n_expert]
    std::vector<double> gate_sum;  // [n_layer * n_expert]
    std::vector<double> reap_sum;  // [n_layer * n_expert]
    std::vector<double> tokens;    // [n_layer]
};

struct route_state {
    int n_layer  = 0;
    int n_expert = 0;
    int cur      = 0;  // current domain index
    bool with_norms = false;
    std::vector<domain_acc> domains;

    // per-graph scratch, keyed by layer
    std::map<int, std::vector<int32_t>> ids;      // [n_tok * k]
    std::map<int, std::vector<float>>   weights;  // [n_tok * k], last seen (scaled overrides norm)
    std::map<int, std::vector<float>>   norms;    // [n_tok * k]
    std::map<int, int64_t>              n_tok;
    std::map<int, int64_t>              k;
    std::vector<uint8_t>                buf;
};

// "ffn_moe_topk-12" -> 12. Exact match only: llama.cpp also reports derived
// nodes such as "ffn_moe_topk-12 (cont) (reshaped)" or "ffn_moe_weighted-12 (view)",
// which have other shapes and must be ignored.
static int layer_suffix(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0 || name[n] != '-' || name[n + 1] == '\0') {
        return -1;
    }
    for (const char * c = name + n + 1; *c; ++c) {
        if (*c < '0' || *c > '9') {
            return -1;
        }
    }
    return atoi(name + n + 1);
}

static const uint8_t * tensor_bytes(ggml_tensor * t, std::vector<uint8_t> & buf) {
    if (t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer)) {
        return (const uint8_t *) t->data;
    }
    buf.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    return buf.data();
}

static bool route_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (route_state *) user_data;
    const char * name = t->name;
    int il;
    enum { NONE, TOPK, W, WEIGHTED } kind = NONE;
    if ((il = layer_suffix(name, "ffn_moe_topk")) >= 0) {
        kind = TOPK;
    } else if ((il = layer_suffix(name, "ffn_moe_weights_scaled")) >= 0 ||
               (il = layer_suffix(name, "ffn_moe_weights_norm")) >= 0) {
        kind = W;
    } else if (st->with_norms && (il = layer_suffix(name, "ffn_moe_weighted")) >= 0) {
        kind = WEIGHTED;
    }
    if (ask) {
        return kind != NONE;
    }
    if (kind == NONE) {
        return true;
    }

    const uint8_t * data = tensor_bytes(t, st->buf);
    if (kind == TOPK) {
        // int32 expert ids, [k, n_tok] (or flattened); read in ggml element order
        GGML_ASSERT(t->type == GGML_TYPE_I32);
        auto & v = st->ids[il];
        v.resize(ggml_nelements(t));
        size_t x = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
        for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            v[x++] = *(const int32_t *) (data + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0]);
        }
    } else if (kind == W) {
        // [1, k, n_tok] or [k, n_tok] float
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        const bool three = t->ne[0] == 1 && t->ne[2] > 1;
        const int64_t k = three ? t->ne[1] : t->ne[0];
        const int64_t n = three ? t->ne[2] : t->ne[1];
        const size_t sk = three ? t->nb[1] : t->nb[0];
        const size_t sn = three ? t->nb[2] : t->nb[1];
        auto & v = st->weights[il];
        st->k[il] = k;
        st->n_tok[il] = n;
        v.resize(k * n);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < k; ++i) {
                v[j * k + i] = *(const float *) (data + j * sn + i * sk);
            }
        }
    } else {
        // [n_embd, k, n_tok] float: L2 norm of each weighted expert output
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        const int64_t d = t->ne[0], k = t->ne[1], n = t->ne[2];
        auto & v = st->norms[il];
        v.resize(k * n);
        for (int64_t j = 0; j < n; ++j) {
            for (int64_t i = 0; i < k; ++i) {
                double s = 0.0;
                const uint8_t * row = data + j * t->nb[2] + i * t->nb[1];
                for (int64_t e = 0; e < d; ++e) {
                    const float x = *(const float *) (row + e * t->nb[0]);
                    s += (double) x * x;
                }
                v[j * k + i] = (float) std::sqrt(s);
            }
        }
    }
    return true;
}

static void flush(route_state & st) {
    auto & D = st.domains[st.cur];
    for (auto & [il, ids] : st.ids) {
        const auto wit = st.weights.find(il);
        const auto nit = st.norms.find(il);
        if (wit == st.weights.end() || st.k.count(il) == 0) {
            LOG_WRN("layer %d: weights missing for this batch, skipped\n", il);
            continue;
        }
        const int64_t k = st.k[il], n = st.n_tok[il];
        if ((int64_t) ids.size() != k * n || (int64_t) wit->second.size() != k * n) {
            LOG_WRN("layer %d: weights missing for this batch, skipped\n", il);
            continue;
        }
        const bool have_norm = nit != st.norms.end() && (int64_t) nit->second.size() == k * n;
        for (int64_t x = 0; x < k * n; ++x) {
            const int e = ids[x];
            if (e < 0 || e >= st.n_expert) {
                continue;
            }
            const size_t o = (size_t) il * st.n_expert + e;
            const double w = wit->second[x];
            D.count[o] += 1.0;
            D.gate_sum[o] += w;
            D.reap_sum[o] += have_norm ? nit->second[x] : w;
        }
        D.tokens[il] += (double) n;
    }
    st.ids.clear();
    st.weights.clear();
    st.norms.clear();
    st.n_tok.clear();
    st.k.clear();
}

static int meta_int(const llama_model * model, const std::string & key, int def) {
    char buf[128];
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return def;
    }
    return atoi(buf);
}

static std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool write_output(const route_state & st, const std::string & path, const std::string & arch, int64_t n_ctx) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::string hdr = "{\"format\":\"furoshiki-routes-v1\",\"arch\":\"" + arch + "\",\"n_layer\":" +
                      std::to_string(st.n_layer) + ",\"n_expert\":" + std::to_string(st.n_expert) +
                      ",\"n_ctx\":" + std::to_string(n_ctx) + ",\"with_norms\":" + (st.with_norms ? "true" : "false") +
                      ",\"domains\":[";
    for (size_t i = 0; i < st.domains.size(); ++i) {
        hdr += (i ? ",\"" : "\"") + st.domains[i].name + "\"";
    }
    hdr += "]}\n";
    f << "FRST1\n" << hdr;
    for (const auto & D : st.domains) {
        f.write((const char *) D.count.data(),    D.count.size()    * sizeof(double));
        f.write((const char *) D.gate_sum.data(), D.gate_sum.size() * sizeof(double));
        f.write((const char *) D.reap_sum.data(), D.reap_sum.size() * sizeof(double));
        f.write((const char *) D.tokens.data(),   D.tokens.size()   * sizeof(double));
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    route_state st;
    std::string out_path = "routes.frst";
    int64_t max_tokens = 200000;

    // pull out our own flags, hand the rest to llama.cpp's parser
    std::vector<char *> rest = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--domain" && i + 1 < argc) {
            const std::string v = argv[++i];
            const auto eq = v.find('=');
            if (eq == std::string::npos) {
                fprintf(stderr, "--domain expects name=path\n");
                return 1;
            }
            domain_acc d;
            d.name = v.substr(0, eq);
            d.path = v.substr(eq + 1);
            st.domains.push_back(std::move(d));
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--max-tokens" && i + 1 < argc) {
            max_tokens = atoll(argv[++i]);
        } else if (a == "--with-norms") {
            st.with_norms = true;
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (st.domains.empty()) {
        fprintf(stderr, "need at least one --domain name=path\n");
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    // one graph per call so per-layer scratch maps line up with a single ubatch
    params.n_batch  = params.n_ctx;
    params.n_ubatch = params.n_ctx;
    params.cb_eval = route_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to load model\n");
        return 1;
    }

    char arch[64] = { 0 };
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    st.n_layer  = llama_model_n_layer(model);
    st.n_expert = meta_int(model, std::string(arch) + ".expert_count", 0);
    if (st.n_expert <= 0) {
        LOG_ERR("model has no %s.expert_count: not a MoE model\n", arch);
        return 1;
    }
    for (auto & D : st.domains) {
        D.count.assign((size_t) st.n_layer * st.n_expert, 0.0);
        D.gate_sum.assign((size_t) st.n_layer * st.n_expert, 0.0);
        D.reap_sum.assign((size_t) st.n_layer * st.n_expert, 0.0);
        D.tokens.assign(st.n_layer, 0.0);
    }

    // llama.cpp may pad the context; never put more tokens in one call than a single ubatch holds,
    // so each llama_process call is exactly one graph evaluation
    const int64_t n_ctx = std::min<int64_t>({ (int64_t) llama_n_ctx(ctx), (int64_t) llama_n_batch(ctx),
                                               (int64_t) llama_n_ubatch(ctx) });
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    LOG_INF("arch=%s n_layer=%d n_expert=%d n_ctx=%lld domains=%zu\n", arch, st.n_layer, st.n_expert,
            (long long) n_ctx, st.domains.size());

    for (size_t di = 0; di < st.domains.size(); ++di) {
        st.cur = (int) di;
        auto & D = st.domains[di];
        const std::string text = read_file(D.path);
        if (text.empty()) {
            LOG_WRN("domain %s: %s is empty or missing\n", D.name.c_str(), D.path.c_str());
            continue;
        }
        std::vector<llama_token> toks = common_tokenize(ctx, text, add_bos, false);
        const int64_t budget = std::min<int64_t>((int64_t) toks.size(), max_tokens);
        int64_t done = 0;
        for (int64_t off = 0; off < budget; off += n_ctx) {
            const int64_t n = std::min<int64_t>(n_ctx, budget - off);
            if (n < 16) {
                break;
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch batch(ctx);
            for (int64_t i = 0; i < n; ++i) {
                // outputs on every token so the last layer runs its FFN on all of them
                batch.add(toks[off + i], (llama_pos) i, 0, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                LOG_ERR("decode failed at %s offset %lld\n", D.name.c_str(), (long long) off);
                return 1;
            }
            flush(st);
            done += n;
            LOG_INF("[%s] %lld / %lld tokens\n", D.name.c_str(), (long long) done, (long long) budget);
        }
    }

    if (!write_output(st, out_path, arch, n_ctx)) {
        LOG_ERR("failed to write %s\n", out_path.c_str());
        return 1;
    }
    LOG_INF("wrote %s\n", out_path.c_str());
    llama_backend_free();
    return 0;
}
