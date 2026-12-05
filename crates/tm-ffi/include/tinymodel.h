/* Auto-aligned C ABI header for tinymodel (crates/tm-ffi, MIT OR Apache-2.0). */
#pragma once
#ifndef TINYMODEL_H
#define TINYMODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum TmStatus {
    TM_OK = 0,
    TM_ERR_NULL_PTR = 1,
    TM_ERR_INVALID_UTF8 = 2,
    TM_ERR_INVALID_ARG = 3,
    TM_ERR_IO = 4,
    TM_ERR_MODEL = 5,
    TM_ERR_TOKENIZER = 6,
    TM_ERR_TEMPLATE = 7,
    TM_ERR_BUFFER_TOO_SMALL = 8,
    TM_ERR_NON_FINITE = 9,
    TM_ERR_PANIC = 10
} TmStatus;

typedef enum TmKvType {
    TM_KV_F16 = 0,
    TM_KV_Q8_0 = 1
} TmKvType;

typedef struct TmSamplerParams {
    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    uint64_t seed;
    uint32_t max_tokens;
} TmSamplerParams;

typedef struct TmModel TmModel;
typedef struct TmSession TmSession;

/* Returns the last thread-local error message (NULL if no error). Valid until next FFI call on this thread. */
const char *tm_last_error_message(void);

/* Frees a heap string returned by tm_session_chat_json or tm_model_render_chat_json. */
void tm_string_free(char *ptr);

/* Returns default sampling parameters (greedy, max_tokens=128). */
TmSamplerParams tm_sampler_params_default(void);

/* Loads a GGUF model (optionally specifying n_threads=0 for auto) and writes handle to *out_model. */
TmStatus tm_model_load(const char *path, uint32_t n_threads, TmModel **out_model);

/* Frees a model handle (safe to call even while existing TmSession handles remain alive). */
void tm_model_free(TmModel *model);

/* Model metadata queries. */
const char *tm_model_arch(const TmModel *model);
uint32_t tm_model_vocab_size(const TmModel *model);
uint32_t tm_model_n_embd(const TmModel *model);
uint32_t tm_model_n_layers(const TmModel *model);

/* Tokenizes UTF-8 text into out_ids[0..cap]. Always writes required token count to *out_len. */
TmStatus tm_model_encode(
    const TmModel *model,
    const char *text,
    bool add_bos,
    uint32_t *out_ids,
    size_t cap,
    size_t *out_len
);

/* Detokenizes token IDs into NUL-terminated UTF-8 out_buf[0..cap]. Writes byte len (excl. NUL) to *out_len. */
TmStatus tm_model_decode(
    const TmModel *model,
    const uint32_t *ids,
    size_t len,
    char *out_buf,
    size_t cap,
    size_t *out_len
);

/* Creates a new inference session backed by `model`. */
TmStatus tm_session_new(
    const TmModel *model,
    uint32_t max_ctx,
    TmKvType kv_type,
    uint32_t prefix_cache_mib,
    TmSession **out_session
);

/* Frees a session handle. */
void tm_session_free(TmSession *session);

/* Resets session state back to position 0 (retaining prefix cache unless cleared). */
TmStatus tm_session_reset(TmSession *session);

/* Returns current sequence position of session. */
uint32_t tm_session_pos(const TmSession *session);

/* Prefills token IDs (reusing LRU prefix cache). Writes reused cached token count to *out_cached (if non-NULL). */
TmStatus tm_session_prefill(
    TmSession *session,
    const uint32_t *token_ids,
    size_t len,
    size_t *out_cached
);

/* Advances session by one token and optionally returns a read-only pointer to logits[0..vocab_size]. */
TmStatus tm_session_step(
    TmSession *session,
    uint32_t token_id,
    const float **out_logits
);

/* High-level text generation with stop-string holdback (NUL-separated or single stop string optional). */
TmStatus tm_session_generate(
    TmSession *session,
    const char *prompt,
    const TmSamplerParams *params,
    const char *stop_str,
    char *out_buf,
    size_t cap,
    size_t *out_len
);

/* OpenAI-compatible Chat JSON entrypoint: takes ChatCompletionRequest JSON, returns heap JSON string
 * in *out_response_json (caller MUST free via tm_string_free). */
TmStatus tm_session_chat_json(
    TmSession *session,
    const char *request_json,
    char **out_response_json
);

/* Persists session KV/recurrent state to disk (`F-15`). */
TmStatus tm_session_save(
    const TmSession *session,
    const char *path,
    const uint32_t *history_ids,
    size_t history_len
);

/* Validates and restores session KV/recurrent state from disk (`F-15`). */
TmStatus tm_session_load(
    TmSession *session,
    const char *path,
    uint32_t *out_history_ids,
    size_t cap,
    size_t *out_history_len
);

#ifdef __cplusplus
}
#endif

#endif /* TINYMODEL_H */
