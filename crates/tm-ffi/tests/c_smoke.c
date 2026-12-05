/* Standalone C11 smoke test compiled with gcc against crates/tm-ffi/include/tinymodel.h */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "tinymodel.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: c_smoke <model.gguf>\n");
        return 2;
    }

    TmModel *model = NULL;
    assert(tm_model_load(NULL, 0, &model) == TM_ERR_NULL_PTR);
    assert(tm_last_error_message() != NULL);

    TmStatus st = tm_model_load(argv[1], 4, &model);
    if (st != TM_OK) {
        fprintf(stderr, "tm_model_load failed (%d): %s\n", st, tm_last_error_message());
        return 1;
    }
    assert(model != NULL);
    printf("C ABI loaded: arch=%s vocab=%u embd=%u layers=%u\n",
           tm_model_arch(model),
           tm_model_vocab_size(model),
           tm_model_n_embd(model),
           tm_model_n_layers(model));

    uint32_t ids[64];
    size_t n_ids = 0;
    assert(tm_model_encode(model, "Hello from C!", false, ids, 64, &n_ids) == TM_OK);
    assert(n_ids > 0);

    char dec[128];
    size_t dec_len = 0;
    assert(tm_model_decode(model, ids, n_ids, dec, sizeof(dec), &dec_len) == TM_OK);
    assert(strcmp(dec, "Hello from C!") == 0);

    TmSession *sess = NULL;
    assert(tm_session_new(model, 256, TM_KV_Q8_0, 16, &sess) == TM_OK);
    /* Free model first to verify Arc safety across C ABI! */
    tm_model_free(model);

    TmSamplerParams params = tm_sampler_params_default();
    params.max_tokens = 8;
    char out[512];
    size_t out_len = 0;
    assert(tm_session_generate(sess, "The capital of France is", &params, NULL, out, sizeof(out), &out_len) == TM_OK);
    assert(out_len > 0);
    printf("C ABI generate: %s\n", out);

    char *chat_json = NULL;
    const char *req = "{\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}],\"max_tokens\":8,\"temperature\":0.0}";
    assert(tm_session_chat_json(sess, req, &chat_json) == TM_OK);
    assert(chat_json != NULL);
    assert(strstr(chat_json, "\"chat.completion\"") != NULL);
    printf("C ABI chat_json: %s\n", chat_json);
    tm_string_free(chat_json);

    tm_session_free(sess);
    printf("C ABI SMOKE TEST PASSED!\n");
    return 0;
}
