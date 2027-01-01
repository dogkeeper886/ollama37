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
#define MOE_CACHE_MAX_DEVS    16

enum moe_cache_slot_state {
    MOE_SLOT_EMPTY    = 0,
    MOE_SLOT_LOADING  = 1,
    MOE_SLOT_RESIDENT = 2,
    MOE_SLOT_DRAINING = 3,
};

typedef void (*moe_cache_set_tensor_async_fn)(
    ggml_backend_t       backend,
    struct ggml_tensor * tensor,
    const void *         data,
    size_t               offset,
    size_t               size);

typedef void (*moe_cache_copy_record_fn)(
    ggml_backend_t             backend,
    const struct ggml_tensor * slot_map);

typedef void (*moe_cache_set_prefill_plan_fn)(
    ggml_backend_t backend,
    const void *   layers,
    int            n_layers,
    int            n_ring);

typedef void (*moe_cache_promo_record_fn)(ggml_backend_t backend);
typedef bool (*moe_cache_promo_ready_fn)(ggml_backend_t backend);
typedef void (*moe_cache_promo_sync_fn)(ggml_backend_t backend);

typedef int (*moe_cache_fiddler_has_misses_fn)(
    void *                     user_data,
    const struct ggml_tensor * bank,
    int *                      top_k_out);

typedef int (*moe_cache_fiddler_run_fn)(
    void *                     user_data,
    const struct ggml_tensor * bank_gate,
    const struct ggml_tensor * bank_up,
    const struct ggml_tensor * bank_down,
    bool                       swapped,
    int                        glu_op,
    const float *              x_host,
    int                        n_embd,
    float *                    out_host,
    int *                      out_slots);

typedef void (*moe_cache_set_fiddler_fn)(
    ggml_backend_t                  backend,
    moe_cache_fiddler_has_misses_fn has_misses_fn,
    moe_cache_fiddler_run_fn        run_fn,
    void *                          user_data);

typedef void (*moe_cache_prefill_ids_cb)(
    void *          user_data,
    int             cache_slot_idx,
    const int32_t * ids,
    size_t          count);

typedef void (*moe_cache_drain_prefill_ids_fn)(
    ggml_backend_t           backend,
    moe_cache_prefill_ids_cb cb,
    void *                   user_data);

// ABI-compatible with ggml_cuda_moe_prefill_copy / ggml_cuda_moe_prefill_layer in ggml-cuda.cu (#802).
typedef struct {
    const struct ggml_tensor * stage_tensor;
    const void *               host_data;
    size_t                     size;
} moe_cache_prefill_copy_t;

typedef struct {
    int                      ring_slot;
    int                      cache_slot_idx;
    int                      n_copies;
    moe_cache_prefill_copy_t copies[MOE_CACHE_MAX_TENSORS];
} moe_cache_prefill_layer_t;

typedef struct {
    ggml_backend_t                backend;
    moe_cache_set_prefill_plan_fn set_plan;
    int                           n_ring;
    int                           n_layers;
    moe_cache_prefill_layer_t *   layers;
    uint64_t                      bytes_per_graph;
} moe_cache_prefill_dev_t;

typedef struct {
    ggml_backend_t                 backend;
    moe_cache_promo_record_fn      promo_record;
    moe_cache_promo_ready_fn       promo_ready;
    moe_cache_promo_sync_fn        promo_sync;
    moe_cache_set_fiddler_fn       set_fiddler;
    moe_cache_drain_prefill_ids_fn drain_prefill_ids;
    int                            promo_budget;
    bool                           promo_in_flight;
    bool                           promo_queued;
} moe_cache_fiddler_dev_t;

typedef struct {
    struct ggml_tensor * host;       // 3D source weight tensor in host RAM [ne0, ne1, n_experts]
    struct ggml_tensor * bank;       // 3D GPU cache slab tensor [ne0, ne1, n_slots]
    size_t               exp_bytes;  // bytes per expert slice (host->nb[2])
} moe_cache_tensor_t;

typedef struct {
    int                  layer_idx;
    int                  n_experts;
    int                  n_slots;
    int                  fiddler_dev_idx; // >= 0 when Fiddler CPU-on-miss + decaying-LFU is active (#802)
    ggml_backend_t                backend;         // GPU backend for ggml_backend_tensor_set_async
    moe_cache_set_tensor_async_fn copy_set_async;  // optional dedicated copy-stream H2D proc (#787)
    moe_cache_copy_record_fn      copy_record;     // optional copy-stream event record proc (#787)
    struct ggml_tensor *          gpu_slot_map;    // GPU I32 tensor [1, n_experts]
    int32_t            * host_slot_map;   // CPU mirror [n_experts], -1 = absent/not resident
    int32_t            * slot_to_exp;     // [n_slots], -1 = empty
    uint64_t           * slot_tick;       // [n_slots], LRU timestamp
    uint8_t            * slot_state;      // [n_slots], enum moe_cache_slot_state
    float              * exp_freq;        // [n_experts], prompt-warmed decaying-LFU score
    uint64_t             tick;
    uint64_t             decode_steps;
    bool                 slot_map_dirty;
    int                  n_tensors;
    moe_cache_tensor_t   tensors[MOE_CACHE_MAX_TENSORS];
    struct ggml_tensor * active_ids;      // decode ids node for current graph (NULL when inactive)
    int32_t              pending_miss_slots[MOE_CACHE_MAX_TOPK];
    int32_t              pending_miss_exps[MOE_CACHE_MAX_TOPK];
    int                  pending_n_misses;
    int                  pending_top_k;
} moe_cache_layer_t;

typedef struct {
    int                     n_layers;
    moe_cache_layer_t *     layers;
    ggml_backend_t          cpu_backend;
    void *                  cpu_scratch;
    size_t                  cpu_scratch_cap;
    void *                  cpu_meta;
    size_t                  cpu_meta_cap;
    int                     n_prefill_devs;
    moe_cache_prefill_dev_t prefill_devs[MOE_CACHE_MAX_DEVS];
    int                     n_fiddler_devs;
    moe_cache_fiddler_dev_t fiddler_devs[MOE_CACHE_MAX_DEVS];
    uint64_t                decode_step;
    uint64_t                hits;
    uint64_t                misses;
    uint64_t                h2d_bytes;
    uint64_t                eval_calls;
    uint64_t                copy_stream_transfers;
    uint64_t                prefill_graphs;
    uint64_t                prefill_h2d_bytes;
    uint64_t                fiddler_cpu_misses;
    uint64_t                fiddler_promos;
    uint64_t                fiddler_rebalances;
} moe_cache_t;

moe_cache_t * moe_cache_new(int n_layers);
void          moe_cache_free(moe_cache_t * cache);
void          moe_cache_set_cpu_backend(moe_cache_t * cache, ggml_backend_t cpu_backend);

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
void moe_cache_set_copy_hooks(
    moe_cache_t *                 cache,
    int                           slot_idx,
    moe_cache_set_tensor_async_fn set_fn,
    moe_cache_copy_record_fn      record_fn);

// #802 item 1: prefill streaming ring management (reusing the idle decode slab buffer).
bool moe_cache_backend_supports_prefill(ggml_backend_t backend);
int  moe_cache_add_prefill_dev(
    moe_cache_t *                 cache,
    ggml_backend_t                backend,
    int                           n_ring,
    int                           n_layers,
    moe_cache_set_prefill_plan_fn override_fn);
bool moe_cache_set_prefill_layer(
    moe_cache_t * cache,
    int           dev_idx,
    int           layer_ord,
    int           ring_slot,
    int           cache_slot_idx);
bool moe_cache_add_prefill_copy(
    moe_cache_t *              cache,
    int                        dev_idx,
    int                        layer_ord,
    const struct ggml_tensor * stage_tensor,
    const void *               host_data,
    size_t                     size);
void moe_cache_arm_prefill(moe_cache_t * cache, bool enable);
void moe_cache_invalidate_all(moe_cache_t * cache);

// #802 item 2: Fiddler CPU-on-miss + prompt-warmed decaying-LFU management.
bool moe_cache_backend_supports_fiddler(ggml_backend_t backend);
int  moe_cache_add_fiddler_dev(
    moe_cache_t *  cache,
    ggml_backend_t backend,
    int            promo_budget);
int  moe_cache_add_fiddler_dev_for_test(
    moe_cache_t *             cache,
    int                       promo_budget,
    moe_cache_promo_record_fn promo_record,
    moe_cache_promo_ready_fn  promo_ready,
    moe_cache_promo_sync_fn   promo_sync);
bool moe_cache_enable_layer_fiddler(moe_cache_t * cache, int slot_idx, int fiddler_dev_idx);
void moe_cache_begin_decode(moe_cache_t * cache);
void moe_cache_end_decode(moe_cache_t * cache);
void moe_cache_tally_prefill_ids(moe_cache_t * cache, int slot_idx, const int32_t * ids, size_t count);
void moe_cache_commit_promos_dev(moe_cache_t * cache, int fiddler_dev_idx);

// Pure LRU step on a single layer (also called directly by CGo unit tests).
// When do_transfer is true, issues ggml_backend_tensor_set_async for missing experts
// and the updated gpu_slot_map.
bool moe_cache_step_layer_ids(
    moe_cache_t *   cache,
    int             slot_idx,
    const int32_t * ids,
    int             top_k,
    bool            do_transfer);

// Fiddler CPU-on-miss + decaying-LFU step on a single layer (also called by unit tests).
bool moe_cache_step_fiddler_layer_ids(
    moe_cache_t *   cache,
    int             slot_idx,
    const int32_t * ids,
    int             top_k,
    bool            do_transfer);

// Executes missed experts on cache->cpu_backend (also called directly by CGo unit tests).
int moe_cache_fiddler_run_cpu(
    void *                     user_data,
    const struct ggml_tensor * bank_gate,
    const struct ggml_tensor * bank_up,
    const struct ggml_tensor * bank_down,
    bool                       swapped,
    int                        glu_op,
    const float *              x_host,
    int                        n_embd,
    float *                    out_host,
    int *                      out_slots);

bool moe_cache_eval_cb(struct ggml_tensor * t, bool ask, void * user_data);
ggml_backend_sched_eval_callback moe_cache_eval_cb_ptr(void);

void moe_cache_stats(
    const moe_cache_t * cache,
    uint64_t *          hits,
    uint64_t *          misses,
    uint64_t *          h2d_bytes,
    uint64_t *          eval_calls,
    uint64_t *          copy_stream_transfers);

void moe_cache_fiddler_stats(
    const moe_cache_t * cache,
    uint64_t *          cpu_misses,
    uint64_t *          promos,
    uint64_t *          rebalances);

#ifdef __cplusplus
}
#endif

#endif // OLLAMA_MOE_CACHE_H
