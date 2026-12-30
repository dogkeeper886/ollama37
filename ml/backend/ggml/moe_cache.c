#include "moe_cache.h"

#include <stdlib.h>
#include <string.h>

moe_cache_t * moe_cache_new(int n_layers) {
    if (n_layers <= 0) {
        return NULL;
    }
    moe_cache_t * c = (moe_cache_t *) calloc(1, sizeof(moe_cache_t));
    if (!c) {
        return NULL;
    }
    c->layers = (moe_cache_layer_t *) calloc((size_t) n_layers, sizeof(moe_cache_layer_t));
    if (!c->layers) {
        free(c);
        return NULL;
    }
    c->n_layers = n_layers;
    for (int i = 0; i < n_layers; i++) {
        c->layers[i].layer_idx = -1;
    }
    return c;
}

void moe_cache_free(moe_cache_t * cache) {
    if (!cache) {
        return;
    }
    if (cache->layers) {
        for (int i = 0; i < cache->n_layers; i++) {
            free(cache->layers[i].host_slot_map);
            free(cache->layers[i].slot_to_exp);
            free(cache->layers[i].slot_tick);
        }
        free(cache->layers);
    }
    for (int d = 0; d < cache->n_prefill_devs; d++) {
        free(cache->prefill_devs[d].layers);
    }
    free(cache);
}

bool moe_cache_init_layer(
    moe_cache_t *        cache,
    int                  slot_idx,
    int                  layer_idx,
    int                  n_experts,
    int                  n_slots,
    ggml_backend_t       backend,
    struct ggml_tensor * gpu_slot_map) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers || n_experts <= 0 || n_slots <= 0) {
        return false;
    }
    moe_cache_layer_t * l = &cache->layers[slot_idx];
    l->layer_idx = layer_idx;
    l->n_experts = n_experts;
    l->n_slots = n_slots;
    l->backend = backend;
    l->copy_set_async = NULL;
    l->copy_record = NULL;
    if (backend != NULL) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
        if (reg != NULL) {
            moe_cache_set_tensor_async_fn set_fn = (moe_cache_set_tensor_async_fn)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_set_tensor_async");
            moe_cache_copy_record_fn rec_fn = (moe_cache_copy_record_fn)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_copy_record");
            if (set_fn != NULL && rec_fn != NULL) {
                l->copy_set_async = set_fn;
                l->copy_record = rec_fn;
            }
        }
    }
    l->gpu_slot_map = gpu_slot_map;
    l->tick = 0;
    l->slot_map_dirty = true;
    l->n_tensors = 0;
    l->active_ids = NULL;

    l->host_slot_map = (int32_t *) malloc((size_t) n_experts * sizeof(int32_t));
    l->slot_to_exp = (int32_t *) malloc((size_t) n_slots * sizeof(int32_t));
    l->slot_tick = (uint64_t *) calloc((size_t) n_slots, sizeof(uint64_t));
    if (!l->host_slot_map || !l->slot_to_exp || !l->slot_tick) {
        free(l->host_slot_map);
        free(l->slot_to_exp);
        free(l->slot_tick);
        l->host_slot_map = NULL;
        l->slot_to_exp = NULL;
        l->slot_tick = NULL;
        return false;
    }
    for (int i = 0; i < n_experts; i++) {
        l->host_slot_map[i] = -1;
    }
    for (int i = 0; i < n_slots; i++) {
        l->slot_to_exp[i] = -1;
    }
    return true;
}

bool moe_cache_add_tensor(
    moe_cache_t *        cache,
    int                  slot_idx,
    struct ggml_tensor * host,
    struct ggml_tensor * bank) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers || !host || !bank) {
        return false;
    }
    moe_cache_layer_t * l = &cache->layers[slot_idx];
    if (l->n_tensors >= MOE_CACHE_MAX_TENSORS) {
        return false;
    }
    if (host->nb[2] == 0 || host->nb[2] != bank->nb[2]) {
        return false;
    }
    moe_cache_tensor_t * mt = &l->tensors[l->n_tensors++];
    mt->host = host;
    mt->bank = bank;
    mt->exp_bytes = host->nb[2];
    return true;
}

void moe_cache_reset_active(moe_cache_t * cache) {
    if (!cache) {
        return;
    }
    for (int i = 0; i < cache->n_layers; i++) {
        cache->layers[i].active_ids = NULL;
    }
}

void moe_cache_set_active_ids(moe_cache_t * cache, int slot_idx, struct ggml_tensor * ids) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers) {
        return;
    }
    cache->layers[slot_idx].active_ids = ids;
}

void moe_cache_set_copy_hooks(
    moe_cache_t *                 cache,
    int                           slot_idx,
    moe_cache_set_tensor_async_fn set_fn,
    moe_cache_copy_record_fn      record_fn) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers) {
        return;
    }
    cache->layers[slot_idx].copy_set_async = set_fn;
    cache->layers[slot_idx].copy_record = record_fn;
}

static moe_cache_set_prefill_plan_fn moe_cache_lookup_prefill_proc(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (reg == NULL) {
        return NULL;
    }
    return (moe_cache_set_prefill_plan_fn)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_set_prefill_plan");
}

bool moe_cache_backend_supports_prefill(ggml_backend_t backend) {
    return moe_cache_lookup_prefill_proc(backend) != NULL;
}

int moe_cache_add_prefill_dev(
    moe_cache_t *                 cache,
    ggml_backend_t                backend,
    int                           n_ring,
    int                           n_layers,
    moe_cache_set_prefill_plan_fn override_fn) {
    if (!cache || n_ring <= 0 || n_ring > 2 || n_layers <= 0 || cache->n_prefill_devs >= MOE_CACHE_MAX_DEVS) {
        return -1;
    }
    moe_cache_set_prefill_plan_fn fn = override_fn ? override_fn : moe_cache_lookup_prefill_proc(backend);
    if (!fn) {
        return -1;
    }
    moe_cache_prefill_layer_t * layers = (moe_cache_prefill_layer_t *) calloc((size_t) n_layers, sizeof(moe_cache_prefill_layer_t));
    if (!layers) {
        return -1;
    }
    int idx = cache->n_prefill_devs++;
    moe_cache_prefill_dev_t * pd = &cache->prefill_devs[idx];
    pd->backend = backend;
    pd->set_plan = fn;
    pd->n_ring = n_ring;
    pd->n_layers = n_layers;
    pd->layers = layers;
    pd->bytes_per_graph = 0;
    return idx;
}

bool moe_cache_set_prefill_layer(
    moe_cache_t * cache,
    int           dev_idx,
    int           layer_ord,
    int           ring_slot) {
    if (!cache || dev_idx < 0 || dev_idx >= cache->n_prefill_devs) {
        return false;
    }
    moe_cache_prefill_dev_t * pd = &cache->prefill_devs[dev_idx];
    if (layer_ord < 0 || layer_ord >= pd->n_layers || ring_slot < 0 || ring_slot >= pd->n_ring) {
        return false;
    }
    pd->layers[layer_ord].ring_slot = ring_slot;
    pd->layers[layer_ord].n_copies = 0;
    return true;
}

bool moe_cache_add_prefill_copy(
    moe_cache_t *              cache,
    int                        dev_idx,
    int                        layer_ord,
    const struct ggml_tensor * stage_tensor,
    const void *               host_data,
    size_t                     size) {
    if (!cache || dev_idx < 0 || dev_idx >= cache->n_prefill_devs || !stage_tensor || !host_data || size == 0) {
        return false;
    }
    moe_cache_prefill_dev_t * pd = &cache->prefill_devs[dev_idx];
    if (layer_ord < 0 || layer_ord >= pd->n_layers) {
        return false;
    }
    moe_cache_prefill_layer_t * pl = &pd->layers[layer_ord];
    if (pl->n_copies >= MOE_CACHE_MAX_TENSORS) {
        return false;
    }
    moe_cache_prefill_copy_t * cp = &pl->copies[pl->n_copies++];
    cp->stage_tensor = stage_tensor;
    cp->host_data = host_data;
    cp->size = size;
    pd->bytes_per_graph += (uint64_t) size;
    return true;
}

void moe_cache_arm_prefill(moe_cache_t * cache, bool enable) {
    if (!cache) {
        return;
    }
    for (int d = 0; d < cache->n_prefill_devs; d++) {
        moe_cache_prefill_dev_t * pd = &cache->prefill_devs[d];
        if (!pd->set_plan) {
            continue;
        }
        if (enable) {
            pd->set_plan(pd->backend, pd->layers, pd->n_layers, pd->n_ring);
            cache->prefill_h2d_bytes += pd->bytes_per_graph;
        } else {
            pd->set_plan(pd->backend, NULL, 0, 0);
        }
    }
    if (enable && cache->n_prefill_devs > 0) {
        cache->prefill_graphs++;
    }
}

void moe_cache_invalidate_all(moe_cache_t * cache) {
    if (!cache || !cache->layers) {
        return;
    }
    for (int i = 0; i < cache->n_layers; i++) {
        moe_cache_layer_t * l = &cache->layers[i];
        if (l->host_slot_map) {
            for (int e = 0; e < l->n_experts; e++) {
                l->host_slot_map[e] = -1;
            }
        }
        if (l->slot_to_exp) {
            for (int s = 0; s < l->n_slots; s++) {
                l->slot_to_exp[s] = -1;
            }
        }
        if (l->slot_tick) {
            memset(l->slot_tick, 0, (size_t) l->n_slots * sizeof(uint64_t));
        }
        l->tick = 0;
        l->slot_map_dirty = true;
    }
}

bool moe_cache_step_layer_ids(
    moe_cache_t *   cache,
    int             slot_idx,
    const int32_t * ids,
    int             top_k,
    bool            do_transfer) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers || !ids || top_k <= 0) {
        return false;
    }
    moe_cache_layer_t * l = &cache->layers[slot_idx];
    if (top_k > l->n_slots) {
        return false;
    }

    // Pass 1: touch all hits first so no expert needed by the current token can be evicted in Pass 2.
    int n_misses = 0;
    for (int k = 0; k < top_k; k++) {
        int32_t e = ids[k];
        if (e < 0 || e >= l->n_experts) {
            return false;
        }
        int32_t s = l->host_slot_map[e];
        if (s >= 0) {
            l->slot_tick[s] = ++l->tick;
            cache->hits++;
        } else {
            n_misses++;
        }
    }

    // Pass 2: evict LRU slots for misses and stream missing expert slices from host RAM to GPU bank.
    const bool use_copy_stream = (l->copy_set_async != NULL && l->copy_record != NULL);
    bool issued_copy = false;
    if (n_misses > 0) {
        for (int k = 0; k < top_k; k++) {
            int32_t e = ids[k];
            if (l->host_slot_map[e] >= 0) {
                continue; // hit in Pass 1 or duplicate ID already loaded in this token
            }
            cache->misses++;

            // Pick an empty slot (slot_tick == 0) or the least-recently-used slot.
            int victim = 0;
            uint64_t best_tick = l->slot_tick[0];
            for (int s = 1; s < l->n_slots; s++) {
                if (l->slot_tick[s] < best_tick) {
                    best_tick = l->slot_tick[s];
                    victim = s;
                    if (best_tick == 0) {
                        break;
                    }
                }
            }

            int32_t prev_exp = l->slot_to_exp[victim];
            if (prev_exp >= 0 && prev_exp < l->n_experts) {
                l->host_slot_map[prev_exp] = -1;
            }
            l->slot_to_exp[victim] = e;
            l->host_slot_map[e] = victim;
            l->slot_tick[victim] = ++l->tick;
            l->slot_map_dirty = true;

            if (do_transfer && l->backend != NULL) {
                for (int m = 0; m < l->n_tensors; m++) {
                    moe_cache_tensor_t * mt = &l->tensors[m];
                    const char * src_ptr = (const char *) mt->host->data + (size_t) e * mt->exp_bytes;
                    size_t dst_off = (size_t) victim * mt->exp_bytes;
                    if (use_copy_stream) {
                        l->copy_set_async(l->backend, mt->bank, src_ptr, dst_off, mt->exp_bytes);
                        issued_copy = true;
                    } else {
                        ggml_backend_tensor_set_async(l->backend, mt->bank, src_ptr, dst_off, mt->exp_bytes);
                    }
                    cache->h2d_bytes += (uint64_t) mt->exp_bytes;
                }
            }
        }
    }

    if (do_transfer && l->slot_map_dirty && l->backend != NULL && l->gpu_slot_map != NULL) {
        size_t map_bytes = (size_t) l->n_experts * sizeof(int32_t);
        if (use_copy_stream) {
            l->copy_set_async(l->backend, l->gpu_slot_map, l->host_slot_map, 0, map_bytes);
            issued_copy = true;
        } else {
            ggml_backend_tensor_set_async(l->backend, l->gpu_slot_map, l->host_slot_map, 0, map_bytes);
        }
        cache->h2d_bytes += (uint64_t) map_bytes;
        l->slot_map_dirty = false;
    }

    if (use_copy_stream && issued_copy && l->backend != NULL) {
        l->copy_record(l->backend, l->gpu_slot_map);
        cache->copy_stream_transfers++;
    }

    return true;
}

bool moe_cache_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    moe_cache_t * cache = (moe_cache_t *) user_data;
    if (!cache || !t) {
        return false;
    }
    int found = -1;
    for (int i = 0; i < cache->n_layers; i++) {
        if (cache->layers[i].active_ids == t) {
            found = i;
            break;
        }
    }
    if (found < 0) {
        return false;
    }
    if (ask) {
        return true;
    }

    cache->eval_calls++;
    if (t->type != GGML_TYPE_I32 || t->ne[1] != 1) {
        return true;
    }
    int top_k = (int) t->ne[0];
    if (top_k <= 0 || top_k > MOE_CACHE_MAX_TOPK) {
        return true;
    }
    int32_t ids[MOE_CACHE_MAX_TOPK];
    ggml_backend_tensor_get(t, ids, 0, (size_t) top_k * sizeof(int32_t));
    moe_cache_step_layer_ids(cache, found, ids, top_k, true);
    return true;
}

ggml_backend_sched_eval_callback moe_cache_eval_cb_ptr(void) {
    return moe_cache_eval_cb;
}

void moe_cache_stats(
    const moe_cache_t * cache,
    uint64_t *          hits,
    uint64_t *          misses,
    uint64_t *          h2d_bytes,
    uint64_t *          eval_calls,
    uint64_t *          copy_stream_transfers) {
    if (!cache) {
        if (hits) *hits = 0;
        if (misses) *misses = 0;
        if (h2d_bytes) *h2d_bytes = 0;
        if (eval_calls) *eval_calls = 0;
        if (copy_stream_transfers) *copy_stream_transfers = 0;
        return;
    }
    if (hits) *hits = cache->hits;
    if (misses) *misses = cache->misses;
    if (h2d_bytes) *h2d_bytes = cache->h2d_bytes;
    if (eval_calls) *eval_calls = cache->eval_calls;
    if (copy_stream_transfers) *copy_stream_transfers = cache->copy_stream_transfers;
}
