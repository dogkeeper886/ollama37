#ifndef OLLAMA_MOE_CACHE_H
#define OLLAMA_MOE_CACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MOE_CACHE_MAX_TENSORS 4
#define MOE_CACHE_MAX_TOPK    64

typedef struct {
    struct ggml_tensor * host;       // 3D source weight tensor in host RAM [ne0, ne1, n_experts]
    struct ggml_tensor * bank;       // 3D GPU cache slab tensor [ne0, ne1, n_slots]
    size_t               exp_bytes;  // bytes per expert slice (host->nb[2])
} moe_cache_tensor_t;

typedef struct {
    int                  layer_idx;
    int                  n_experts;
    int                  n_slots;
    ggml_backend_t       backend;         // GPU backend for ggml_backend_tensor_set_async
    struct ggml_tensor * gpu_slot_map;    // GPU I32 tensor [1, n_experts]
    int32_t            * host_slot_map;   // CPU mirror [n_experts], -1 = absent
    int32_t            * slot_to_exp;     // [n_slots], -1 = empty
    uint64_t           * slot_tick;       // [n_slots], LRU timestamp
    uint64_t             tick;
    bool                 slot_map_dirty;
    int                  n_tensors;
    moe_cache_tensor_t   tensors[MOE_CACHE_MAX_TENSORS];
    struct ggml_tensor * active_ids;      // decode ids node for current graph (NULL when inactive)
} moe_cache_layer_t;

typedef struct {
    int                 n_layers;
    moe_cache_layer_t * layers;
    uint64_t            hits;
    uint64_t            misses;
    uint64_t            h2d_bytes;
    uint64_t            eval_calls;
} moe_cache_t;

moe_cache_t * moe_cache_new(int n_layers);
void          moe_cache_free(moe_cache_t * cache);

bool moe_cache_init_layer(
    moe_cache_t *        cache,
    int                  slot_idx,
    int                  layer_idx,
    int                  n_experts,
    int                  n_slots,
    ggml_backend_t       backend,
    struct ggml_tensor * gpu_slot_map);

bool moe_cache_add_tensor(
    moe_cache_t *        cache,
    int                  slot_idx,
    struct ggml_tensor * host,
    struct ggml_tensor * bank);

void moe_cache_reset_active(moe_cache_t * cache);
void moe_cache_set_active_ids(moe_cache_t * cache, int slot_idx, struct ggml_tensor * ids);

// Pure LRU step on a single layer (also called directly by CGo unit tests).
// When do_transfer is true, issues ggml_backend_tensor_set_async for missing experts
// and the updated gpu_slot_map.
bool moe_cache_step_layer_ids(
    moe_cache_t *   cache,
    int             slot_idx,
    const int32_t * ids,
    int             top_k,
    bool            do_transfer);

bool moe_cache_eval_cb(struct ggml_tensor * t, bool ask, void * user_data);
ggml_backend_sched_eval_callback moe_cache_eval_cb_ptr(void);

void moe_cache_stats(
    const moe_cache_t * cache,
    uint64_t *          hits,
    uint64_t *          misses,
    uint64_t *          h2d_bytes,
    uint64_t *          eval_calls);

#ifdef __cplusplus
}
#endif

#endif // OLLAMA_MOE_CACHE_H
