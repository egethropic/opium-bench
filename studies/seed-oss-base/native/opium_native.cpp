// Thin ABI-stable bridge to the pinned official llama.cpp build.
// The model's quantized weights are never converted or edited.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

using hook_t = int (*)(int layer, float * vector, int length, void * user);
struct opium_model {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    hook_t hook = nullptr;
    void * hook_user = nullptr;
    uint64_t capture_mask = 0;
    bool callback_failed = false;
    int hidden = 0;
    std::string error;
    std::vector<float> scratch;
};
static thread_local std::string last_error;

static bool intercept(ggml_tensor * t, bool ask, void * ud) {
    auto * m = static_cast<opium_model *>(ud);
    if (!m->hook || std::strncmp(t->name, "l_out-", 6) != 0) return ask ? false : true;
    char * end = nullptr;
    const long layer = std::strtol(t->name + 6, &end, 10);
    const bool selected = end && *end == '\0' && layer >= 0 && layer < 64 &&
        (m->capture_mask & (uint64_t(1) << layer));
    if (ask) return selected;
    if (!selected) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != m->hidden || t->nb[0] != sizeof(float)) {
        m->error = "Selected residual is not an F32 hidden-width tensor";
        m->callback_failed = true;
        return false;
    }
    // Capture only the final position of a single-sequence batch. The scheduler
    // synchronizes this node before invoking us and computes descendants later.
    const size_t offset = (t->ne[1] - 1) * t->nb[1] + (t->ne[2] - 1) * t->nb[2] +
                          (t->ne[3] - 1) * t->nb[3];
    m->scratch.resize(m->hidden);
    ggml_backend_tensor_get(t, m->scratch.data(), offset, m->hidden * sizeof(float));
    int changed = m->hook(int(layer), m->scratch.data(), m->hidden, m->hook_user);
    if (changed < 0 || !std::all_of(m->scratch.begin(), m->scratch.end(),
                                   [](float x) { return std::isfinite(x); })) {
        m->error = "Python hook failed or produced nonfinite residual";
        m->callback_failed = true;
        return false;
    }
    if (changed) ggml_backend_tensor_set(t, m->scratch.data(), offset, m->hidden * sizeof(float));
    return true;
}

API const char * ob_error(void * h) { return h ? static_cast<opium_model *>(h)->error.c_str() : last_error.c_str(); }
API void ob_free(void * h) {
    auto * m = static_cast<opium_model *>(h);
    if (!m) return;
    if (m->ctx) llama_free(m->ctx);
    if (m->model) llama_model_free(m->model);
    delete m;
}
API void * ob_load(const char * path, int n_ctx, int n_batch, int threads) {
    auto * m = new opium_model;
    try {
        ggml_backend_load_all();
        llama_backend_init();
        auto * gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) throw std::runtime_error("GPU backend unavailable; CPU fallback is forbidden");
        auto mp = llama_model_default_params();
        ggml_backend_dev_t devices[] = {gpu, nullptr};
        mp.devices = devices;
        // llama.cpp normally leaves the input embedding on CPU even with every
        // decoder layer offloaded. Explicitly place it on the same GPU as well.
        llama_model_tensor_buft_override overrides[] = {
            {"token_embd\\.weight", ggml_backend_dev_buffer_type(gpu)}, {nullptr, nullptr}};
        mp.tensor_buft_overrides = overrides;
        mp.n_gpu_layers = -1;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = 0;
        mp.load_mtp = false;
        m->model = llama_model_load_from_file(path, mp);
        if (!m->model) throw std::runtime_error("Failed to load the requested GGUF");
        m->vocab = llama_model_get_vocab(m->model);
        m->hidden = llama_model_n_embd(m->model);
        if (llama_model_n_layer(m->model) > 64)
            throw std::runtime_error("At most 64 main blocks are supported");
        auto cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = n_batch;
        cp.n_ubatch = n_batch;
        cp.n_seq_max = 1;
        cp.n_threads = threads;
        cp.n_threads_batch = threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.offload_kqv = true;
        cp.op_offload = true;
        cp.cb_eval = intercept;
        cp.cb_eval_user_data = m;
        m->ctx = llama_init_from_model(m->model, cp);
        if (!m->ctx) throw std::runtime_error("Failed to initialize GPU context");
        return m;
    } catch (const std::exception & e) {
        last_error = e.what();
        ob_free(m);
        return nullptr;
    }
}
API int ob_layers(void * h) {
    auto * m = static_cast<opium_model *>(h);
    return llama_model_n_layer(m->model);
}
API int ob_hidden(void * h) { return static_cast<opium_model *>(h)->hidden; }
API int ob_vocab(void * h) { return llama_vocab_n_tokens(static_cast<opium_model *>(h)->vocab); }
API int ob_context(void * h) { return llama_n_ctx(static_cast<opium_model *>(h)->ctx); }
API int ob_meta_count(void * h) { return llama_model_meta_count(static_cast<opium_model *>(h)->model); }
API int ob_meta_key(void * h, int i, char * s, int n) {
    return llama_model_meta_key_by_index(static_cast<opium_model *>(h)->model, i, s, n);
}
API int ob_meta_value(void * h, int i, char * s, int n) {
    return llama_model_meta_val_str_by_index(static_cast<opium_model *>(h)->model, i, s, n);
}
API const char * ob_template(void * h) { return llama_model_chat_template(static_cast<opium_model *>(h)->model, nullptr); }
API int ob_is_eog(void * h, int token) { return llama_vocab_is_eog(static_cast<opium_model *>(h)->vocab, token); }
API int ob_tokenize(void * h, const char * s, int len, int * ids, int n, int special, int parse) {
    return llama_tokenize(static_cast<opium_model *>(h)->vocab, s, len, ids, n, special, parse);
}
API int ob_detokenize(void * h, const int * ids, int n, char * s, int len, int special) {
    return llama_detokenize(static_cast<opium_model *>(h)->vocab, ids, n, s, len, false, special);
}
API void ob_reset(void * h) { llama_memory_clear(llama_get_memory(static_cast<opium_model *>(h)->ctx), true); }
API int ob_eval(void * h, const int * ids, int n, uint64_t capture_mask, hook_t hook, void * user, float * logits) {
    auto * m = static_cast<opium_model *>(h);
    m->capture_mask = capture_mask;
    m->hook = hook;
    m->hook_user = user;
    m->callback_failed = false;
    m->error.clear();
    auto batch = llama_batch_get_one(const_cast<int *>(ids), n);
    int rc = llama_decode(m->ctx, batch);
    m->hook = nullptr;
    if (m->callback_failed) return -99;
    if (rc != 0) { m->error = "llama_decode failed with code " + std::to_string(rc); return rc; }
    const float * src = llama_get_logits_ith(m->ctx, -1);
    if (!src) { m->error = "No logits returned"; return -98; }
    std::memcpy(logits, src, sizeof(float) * llama_vocab_n_tokens(m->vocab));
    return 0;
}
