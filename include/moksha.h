/* MOKSHA — public embedding ABI (C99 / C++20).
 *
 * Clean-room MoE GGUF inference engine for x86-64 Linux and Windows.
 * All state lives behind moksha_ctx; the caller never touches internals.
 */
#ifndef MOKSHA_H
#define MOKSHA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOKSHA_VERSION "0.1.0"

typedef struct moksha_ctx moksha_ctx;

typedef struct moksha_opts {
    int n_threads;        /* total worker threads, caller included; 0 => 1   */
    int paged;            /* 1 => stream experts through the slot arena      */
    int zero_copy;        /* 1 => execute over the mapping (regime A); 0 requires
                           * paged=1 and copies experts into the slot arena  */
    int slots;            /* expert slots when paged; 0 => derive from RAM   */
    int n_ctx;            /* context length; 0 => fit to RAM                 */
    const char* telemetry;/* optional JSONL trace path                       */
    /* Weight-tied looping: layers [loop_begin, loop_end) are executed `loops`
     * times over the same weights. loops <= 1 is the plain decoder; loop_end 0
     * means block_count. Each extra pass costs KV storage for the span.       */
    int loops;            /* 0 or 1 => no looping                            */
    int loop_begin;       /* first layer of the looped span (0 => layer 0)    */
    int loop_end;         /* one past the last looped layer (0 => block_count)*/
    /* Slot victim rule when every expert slot is live: 0 = engine default
     * (lfu: ranks every live slot by LFU with aging), 1 = next-use (also
     * protects the experts the running layer needs or the Fate predictor
     * expects), 2 = least-stale (evicts the slot whose expert was touched
     * longest ago, ignoring frequency and the hint). Pure cache policy, so it
     * changes I/O counts but never logits. */
    int evict;
    /* 1 => store KV in the Q4_0-compressed ring (7.1x smaller than FP32). */
    int kv_compressed;
    /* Load-time expert bake: 0 => execute the checkpoint's own expert formats,
     * 4 => re-pack every routed expert slab into Q4_0 in RAM, 8 => Q8_0. One
     * conversion pass at load, then decode runs the Q4_0/Q8_0 int-dot GEMV over
     * resident memory instead of the source format over the mapping. Costs
     * elements * 4.5 or 8.5 bits of RAM and forces resident mode (no slots). */
    int bake;
} moksha_opts;

/* Loads a GGUF model. Returns NULL and fills err on failure. */
moksha_ctx* moksha_load(const char* path, const moksha_opts* opts, char* err, size_t err_len);
void moksha_free(moksha_ctx* ctx);

const char* moksha_arch(const moksha_ctx* ctx);
int moksha_n_ctx(const moksha_ctx* ctx);
int moksha_vocab(const moksha_ctx* ctx);
int moksha_position(const moksha_ctx* ctx);
int moksha_n_expert(const moksha_ctx* ctx);
int moksha_loops(const moksha_ctx* ctx);
double moksha_mem_used_mb(const moksha_ctx* ctx);

/* Runs `n_tokens` ids through the model; logits of the last token become
 * visible through moksha_logits(). Returns 0 on success. */
int moksha_eval(moksha_ctx* ctx, const int* tokens, int n_tokens, char* err, size_t err_len);
const float* moksha_logits(const moksha_ctx* ctx, int* n_logits);
void moksha_reset(moksha_ctx* ctx);

/* Encodes text to ids; returns the count written (never exceeds out_cap). */
int moksha_tokenize(const moksha_ctx* ctx, const char* text, int* out, int out_cap);
/* Decodes one token into raw bytes; returns byte count. */
int moksha_detokenize(const moksha_ctx* ctx, int token, char* out, int out_cap);

/* Streams generated text through on_text. Returns tokens emitted, or -1. */
int moksha_generate(moksha_ctx* ctx, const char* prompt, int max_tokens, float temp, int top_k,
                    float top_p, void (*on_text)(const char* bytes, size_t len, void* user),
                    void* user, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* MOKSHA_H */
