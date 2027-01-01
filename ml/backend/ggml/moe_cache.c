#include "moe_cache.h"

#include <stdlib.h>
#include <string.h>

static size_t moe_align64(size_t n) {
    return (n + 63u) & ~(size_t) 63u;
}

static void * moe_lookup_proc(ggml_backend_t backend, const char * name) {
    if (backend == NULL) {
        return NULL;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : NULL;
    if (reg == NULL) {
        return NULL;
    }
    return ggml_backend_reg_get_proc_address(reg, name);
}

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
        c->layers[i].fiddler_dev_idx = -1;
    }
    return c;
}

void moe_cache_free(moe_cache_t * cache) {
    if (!cache) {
        return;
    }
    for (int d = 0; d < cache->n_fiddler_devs; d++) {
        moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[d];
        if (fd->set_fiddler && fd->backend) {
            fd->set_fiddler(fd->backend, NULL, NULL, NULL);
        }
        if (fd->promo_sync && fd->backend) {
            fd->promo_sync(fd->backend);
        }
    }
    if (cache->layers) {
        for (int i = 0; i < cache->n_layers; i++) {
            free(cache->layers[i].host_slot_map);
            free(cache->layers[i].slot_to_exp);
            free(cache->layers[i].slot_tick);
            free(cache->layers[i].slot_state);
            free(cache->layers[i].exp_freq);
        }
        free(cache->layers);
    }
    for (int d = 0; d < cache->n_prefill_devs; d++) {
        free(cache->prefill_devs[d].layers);
    }
    free(cache->cpu_scratch);
    free(cache->cpu_meta);
    free(cache);
}

void moe_cache_set_cpu_backend(moe_cache_t * cache, ggml_backend_t cpu_backend) {
    if (!cache) {
        return;
    }
    cache->cpu_backend = cpu_backend;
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
    l->fiddler_dev_idx = -1;
    l->backend = backend;
    l->copy_set_async = NULL;
    l->copy_record = NULL;
    if (backend != NULL) {
        moe_cache_set_tensor_async_fn set_fn = (moe_cache_set_tensor_async_fn)
            moe_lookup_proc(backend, "ggml_backend_cuda_moe_set_tensor_async");
        moe_cache_copy_record_fn rec_fn = (moe_cache_copy_record_fn)
            moe_lookup_proc(backend, "ggml_backend_cuda_moe_copy_record");
        if (set_fn != NULL && rec_fn != NULL) {
            l->copy_set_async = set_fn;
            l->copy_record = rec_fn;
        }
    }
    l->gpu_slot_map = gpu_slot_map;
    l->tick = 0;
    l->decode_steps = 0;
    l->slot_map_dirty = true;
    l->n_tensors = 0;
    l->active_ids = NULL;
    l->pending_n_misses = 0;
    l->pending_top_k = 0;

    l->host_slot_map = (int32_t *) malloc((size_t) n_experts * sizeof(int32_t));
    l->slot_to_exp = (int32_t *) malloc((size_t) n_slots * sizeof(int32_t));
    l->slot_tick = (uint64_t *) calloc((size_t) n_slots, sizeof(uint64_t));
    l->slot_state = (uint8_t *) calloc((size_t) n_slots, sizeof(uint8_t));
    l->exp_freq = (float *) calloc((size_t) n_experts, sizeof(float));
    if (!l->host_slot_map || !l->slot_to_exp || !l->slot_tick || !l->slot_state || !l->exp_freq) {
        free(l->host_slot_map);
        free(l->slot_to_exp);
        free(l->slot_tick);
        free(l->slot_state);
        free(l->exp_freq);
        l->host_slot_map = NULL;
        l->slot_to_exp = NULL;
        l->slot_tick = NULL;
        l->slot_state = NULL;
        l->exp_freq = NULL;
        return false;
    }
    for (int i = 0; i < n_experts; i++) {
        l->host_slot_map[i] = -1;
    }
    for (int i = 0; i < n_slots; i++) {
        l->slot_to_exp[i] = -1;
        l->slot_state[i] = MOE_SLOT_EMPTY;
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
        cache->layers[i].pending_n_misses = 0;
        cache->layers[i].pending_top_k = 0;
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
    return (moe_cache_set_prefill_plan_fn)
        moe_lookup_proc(backend, "ggml_backend_cuda_moe_set_prefill_plan");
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
    for (int i = 0; i < n_layers; i++) {
        layers[i].cache_slot_idx = -1;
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
    int           ring_slot,
    int           cache_slot_idx) {
    if (!cache || dev_idx < 0 || dev_idx >= cache->n_prefill_devs) {
        return false;
    }
    moe_cache_prefill_dev_t * pd = &cache->prefill_devs[dev_idx];
    if (layer_ord < 0 || layer_ord >= pd->n_layers || ring_slot < 0 || ring_slot >= pd->n_ring) {
        return false;
    }
    pd->layers[layer_ord].ring_slot = ring_slot;
    pd->layers[layer_ord].cache_slot_idx = cache_slot_idx;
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
    if (enable) {
        // Drain any in-flight background decode promotions before prefill overwrites the shared slab.
        for (int d = 0; d < cache->n_fiddler_devs; d++) {
            moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[d];
            if (fd->promo_in_flight && fd->promo_sync) {
                fd->promo_sync(fd->backend);
            }
            fd->promo_in_flight = false;
            fd->promo_queued = false;
        }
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
    for (int d = 0; d < cache->n_fiddler_devs; d++) {
        cache->fiddler_devs[d].promo_in_flight = false;
        cache->fiddler_devs[d].promo_queued = false;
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
        if (l->slot_state) {
            memset(l->slot_state, MOE_SLOT_EMPTY, (size_t) l->n_slots * sizeof(uint8_t));
        }
        l->tick = 0;
        l->slot_map_dirty = true;
        l->pending_n_misses = 0;
    }
}

bool moe_cache_backend_supports_fiddler(ggml_backend_t backend) {
    return moe_lookup_proc(backend, "ggml_backend_cuda_moe_set_tensor_async") != NULL
        && moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_record") != NULL
        && moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_ready") != NULL
        && moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_sync") != NULL
        && moe_lookup_proc(backend, "ggml_backend_cuda_moe_set_fiddler") != NULL
        && moe_lookup_proc(backend, "ggml_backend_cuda_moe_drain_prefill_ids") != NULL;
}

int moe_cache_add_fiddler_dev(moe_cache_t * cache, ggml_backend_t backend, int promo_budget) {
    if (!cache || !backend || promo_budget <= 0 || cache->n_fiddler_devs >= MOE_CACHE_MAX_DEVS) {
        return -1;
    }
    if (!moe_cache_backend_supports_fiddler(backend)) {
        return -1;
    }
    int idx = cache->n_fiddler_devs++;
    moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[idx];
    fd->backend           = backend;
    fd->promo_record      = (moe_cache_promo_record_fn)      moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_record");
    fd->promo_ready       = (moe_cache_promo_ready_fn)       moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_ready");
    fd->promo_sync        = (moe_cache_promo_sync_fn)        moe_lookup_proc(backend, "ggml_backend_cuda_moe_promo_sync");
    fd->set_fiddler       = (moe_cache_set_fiddler_fn)       moe_lookup_proc(backend, "ggml_backend_cuda_moe_set_fiddler");
    fd->drain_prefill_ids = (moe_cache_drain_prefill_ids_fn) moe_lookup_proc(backend, "ggml_backend_cuda_moe_drain_prefill_ids");
    fd->promo_budget      = promo_budget;
    fd->promo_in_flight   = false;
    fd->promo_queued      = false;
    return idx;
}

int moe_cache_add_fiddler_dev_for_test(
    moe_cache_t *             cache,
    int                       promo_budget,
    moe_cache_promo_record_fn promo_record,
    moe_cache_promo_ready_fn  promo_ready,
    moe_cache_promo_sync_fn   promo_sync) {
    if (!cache || promo_budget <= 0 || cache->n_fiddler_devs >= MOE_CACHE_MAX_DEVS) {
        return -1;
    }
    int idx = cache->n_fiddler_devs++;
    moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[idx];
    fd->backend           = NULL;
    fd->promo_record      = promo_record;
    fd->promo_ready       = promo_ready;
    fd->promo_sync        = promo_sync;
    fd->set_fiddler       = NULL;
    fd->drain_prefill_ids = NULL;
    fd->promo_budget      = promo_budget;
    fd->promo_in_flight   = false;
    fd->promo_queued      = false;
    return idx;
}

bool moe_cache_enable_layer_fiddler(moe_cache_t * cache, int slot_idx, int fiddler_dev_idx) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers) {
        return false;
    }
    if (fiddler_dev_idx < 0 || fiddler_dev_idx >= cache->n_fiddler_devs) {
        return false;
    }
    cache->layers[slot_idx].fiddler_dev_idx = fiddler_dev_idx;
    return true;
}

void moe_cache_tally_prefill_ids(moe_cache_t * cache, int slot_idx, const int32_t * ids, size_t count) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers || !ids || count == 0) {
        return;
    }
    moe_cache_layer_t * l = &cache->layers[slot_idx];
    if (!l->exp_freq || l->n_experts <= 0) {
        return;
    }
    uint32_t stack_cnt[512];
    uint32_t * cnt = (l->n_experts <= 512)
        ? stack_cnt
        : (uint32_t *) calloc((size_t) l->n_experts, sizeof(uint32_t));
    if (!cnt) {
        return;
    }
    if (cnt == stack_cnt) {
        memset(stack_cnt, 0, (size_t) l->n_experts * sizeof(uint32_t));
    }
    uint32_t max_cnt = 0;
    for (size_t i = 0; i < count; i++) {
        int32_t e = ids[i];
        if (e >= 0 && e < l->n_experts) {
            uint32_t v = ++cnt[e];
            if (v > max_cnt) {
                max_cnt = v;
            }
        }
    }
    if (max_cnt > 0) {
        // Normalize prompt counts so the hottest prompt expert starts at 4.0:
        // preserves exact Zipfian prompt rank during cold-start fill while letting
        // decode-phase hot experts overtake stale prompt experts within ~6 tokens.
        const float scale = 4.0f / (float) max_cnt;
        for (int e = 0; e < l->n_experts; e++) {
            l->exp_freq[e] = l->exp_freq[e] * 0.25f + (float) cnt[e] * scale;
        }
    }
    if (cnt != stack_cnt) {
        free(cnt);
    }
}

static void moe_cache_prefill_ids_trampoline(void * user_data, int cache_slot_idx, const int32_t * ids, size_t count) {
    moe_cache_tally_prefill_ids((moe_cache_t *) user_data, cache_slot_idx, ids, count);
}

void moe_cache_commit_promos_dev(moe_cache_t * cache, int fiddler_dev_idx) {
    if (!cache || fiddler_dev_idx < 0 || fiddler_dev_idx >= cache->n_fiddler_devs) {
        return;
    }
    for (int i = 0; i < cache->n_layers; i++) {
        moe_cache_layer_t * l = &cache->layers[i];
        if (l->fiddler_dev_idx != fiddler_dev_idx) {
            continue;
        }
        for (int s = 0; s < l->n_slots; s++) {
            if (l->slot_state[s] == MOE_SLOT_LOADING) {
                int32_t e = l->slot_to_exp[s];
                if (e >= 0 && e < l->n_experts) {
                    l->slot_state[s] = MOE_SLOT_RESIDENT;
                    l->host_slot_map[e] = s;
                    l->slot_map_dirty = true;
                } else {
                    l->slot_state[s] = MOE_SLOT_EMPTY;
                    l->slot_to_exp[s] = -1;
                }
            }
        }
    }
    cache->fiddler_devs[fiddler_dev_idx].promo_in_flight = false;
}

static int moe_cache_fiddler_has_misses_cb(void * user_data, const struct ggml_tensor * bank, int * top_k_out) {
    moe_cache_t * cache = (moe_cache_t *) user_data;
    if (!cache || !bank) {
        return 0;
    }
    for (int i = 0; i < cache->n_layers; i++) {
        moe_cache_layer_t * l = &cache->layers[i];
        if (l->fiddler_dev_idx < 0 || l->pending_n_misses <= 0) {
            continue;
        }
        for (int m = 0; m < l->n_tensors; m++) {
            if (l->tensors[m].bank == bank) {
                if (top_k_out) {
                    *top_k_out = l->pending_top_k;
                }
                return l->pending_n_misses;
            }
        }
    }
    return 0;
}

static struct ggml_tensor * moe_find_host_for_bank(moe_cache_layer_t * l, const struct ggml_tensor * bank) {
    if (!l || !bank) {
        return NULL;
    }
    for (int m = 0; m < l->n_tensors; m++) {
        if (l->tensors[m].bank == bank) {
            return l->tensors[m].host;
        }
    }
    return NULL;
}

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
    int *                      out_slots) {
    moe_cache_t * cache = (moe_cache_t *) user_data;
    if (!cache || !cache->cpu_backend || !bank_gate || !bank_down || !x_host || !out_host || !out_slots || n_embd <= 0) {
        return 0;
    }

    moe_cache_layer_t * l = NULL;
    for (int i = 0; i < cache->n_layers; i++) {
        if (moe_find_host_for_bank(&cache->layers[i], bank_gate) != NULL) {
            l = &cache->layers[i];
            break;
        }
    }
    if (!l || l->pending_n_misses <= 0) {
        return 0;
    }

    struct ggml_tensor * host_gate = moe_find_host_for_bank(l, bank_gate);
    struct ggml_tensor * host_up   = bank_up ? moe_find_host_for_bank(l, bank_up) : NULL;
    struct ggml_tensor * host_down = moe_find_host_for_bank(l, bank_down);
    if (!host_gate || !host_down || (bank_up && !host_up)) {
        return 0;
    }

    const int n_misses = l->pending_n_misses;
    for (int m = 0; m < n_misses; m++) {
        out_slots[m] = l->pending_miss_slots[m];
    }

    const size_t meta_need = ggml_tensor_overhead() * 16 + ggml_graph_overhead_custom(16, false) + 4096;
    if (cache->cpu_meta_cap < meta_need) {
        void * p = realloc(cache->cpu_meta, meta_need);
        if (!p) {
            return 0;
        }
        cache->cpu_meta = p;
        cache->cpu_meta_cap = meta_need;
    }

    struct ggml_init_params ip = {
        /*.mem_size   =*/ cache->cpu_meta_cap,
        /*.mem_buffer =*/ cache->cpu_meta,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return 0;
    }

    struct ggml_tensor * x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, 1);
    x_t->data = (void *) x_host;

    struct ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_misses, 1);
    ids_t->data = l->pending_miss_exps;

    struct ggml_tensor * d = NULL;
    if (host_up != NULL) {
        // Pattern A: separate gate + up -> GLU -> down.
        struct ggml_tensor * g   = ggml_mul_mat_id(ctx, host_gate, x_t, ids_t);
        struct ggml_tensor * u   = ggml_mul_mat_id(ctx, host_up, x_t, ids_t);
        struct ggml_tensor * act = ggml_glu_split(ctx, g, u, (enum ggml_glu_op) glu_op);
        d = ggml_mul_mat_id(ctx, host_down, act, ids_t);

        const size_t sz_g   = moe_align64(ggml_nbytes(g));
        const size_t sz_u   = moe_align64(ggml_nbytes(u));
        const size_t sz_act = moe_align64(ggml_nbytes(act));
        const size_t need   = sz_g + sz_u + sz_act + 64;
        if (cache->cpu_scratch_cap < need) {
            void * p = realloc(cache->cpu_scratch, need);
            if (!p) {
                ggml_free(ctx);
                return 0;
            }
            cache->cpu_scratch = p;
            cache->cpu_scratch_cap = need;
        }
        char * base = (char *) (((uintptr_t) cache->cpu_scratch + 63u) & ~(uintptr_t) 63u);
        g->data   = base;
        u->data   = base + sz_g;
        act->data = base + sz_g + sz_u;
        d->data   = out_host;
    } else {
        // Pattern B: concatenated gate_up -> [VIEW, VIEW] -> GLU -> down.
        struct ggml_tensor * gu = ggml_mul_mat_id(ctx, host_gate, x_t, ids_t);
        const int64_t n_ff = gu->ne[0] / 2;
        const size_t sz_gu  = moe_align64(ggml_nbytes(gu));
        const size_t sz_act = moe_align64((size_t) n_ff * (size_t) n_misses * sizeof(float));
        const size_t need   = sz_gu + sz_act + 64;
        if (cache->cpu_scratch_cap < need) {
            void * p = realloc(cache->cpu_scratch, need);
            if (!p) {
                ggml_free(ctx);
                return 0;
            }
            cache->cpu_scratch = p;
            cache->cpu_scratch_cap = need;
        }
        char * base = (char *) (((uintptr_t) cache->cpu_scratch + 63u) & ~(uintptr_t) 63u);
        // Assign gu->data BEFORE creating views so ggml_view_3d computes valid view data pointers.
        gu->data = base;
        struct ggml_tensor * v0 = ggml_view_3d(ctx, gu, n_ff, n_misses, 1, gu->nb[1], gu->nb[2], 0);
        struct ggml_tensor * v1 = ggml_view_3d(ctx, gu, n_ff, n_misses, 1, gu->nb[1], gu->nb[2], (size_t) n_ff * sizeof(float));
        struct ggml_tensor * act = ggml_glu_split(ctx, swapped ? v1 : v0, swapped ? v0 : v1, (enum ggml_glu_op) glu_op);
        d = ggml_mul_mat_id(ctx, host_down, act, ids_t);
        act->data = base + sz_gu;
        d->data   = out_host;
    }

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(gf, d);
    enum ggml_status st = ggml_backend_graph_compute(cache->cpu_backend, gf);
    ggml_free(ctx);
    if (st != GGML_STATUS_SUCCESS) {
        return 0;
    }

    l->pending_n_misses = 0;
    cache->fiddler_cpu_misses += (uint64_t) n_misses;
    return n_misses;
}

void moe_cache_begin_decode(moe_cache_t * cache) {
    if (!cache || cache->n_fiddler_devs <= 0) {
        return;
    }
    cache->decode_step++;
    const bool do_decay = (cache->decode_step % 16u) == 0u;
    if (do_decay) {
        for (int i = 0; i < cache->n_layers; i++) {
            moe_cache_layer_t * l = &cache->layers[i];
            if (l->fiddler_dev_idx >= 0 && l->exp_freq) {
                for (int e = 0; e < l->n_experts; e++) {
                    l->exp_freq[e] *= 0.75f;
                }
            }
        }
    }

    for (int d = 0; d < cache->n_fiddler_devs; d++) {
        moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[d];
        if (fd->drain_prefill_ids && fd->backend) {
            fd->drain_prefill_ids(fd->backend, moe_cache_prefill_ids_trampoline, cache);
        }
        if (fd->promo_in_flight && fd->promo_ready && fd->promo_ready(fd->backend)) {
            moe_cache_commit_promos_dev(cache, d);
        }
        fd->promo_queued = false;
        if (fd->set_fiddler && fd->backend) {
            fd->set_fiddler(fd->backend, moe_cache_fiddler_has_misses_cb, moe_cache_fiddler_run_cpu, cache);
        }
    }
}

void moe_cache_end_decode(moe_cache_t * cache) {
    if (!cache || cache->n_fiddler_devs <= 0) {
        return;
    }
    for (int d = 0; d < cache->n_fiddler_devs; d++) {
        moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[d];
        if (fd->set_fiddler && fd->backend) {
            fd->set_fiddler(fd->backend, NULL, NULL, NULL);
        }
        if (fd->promo_queued && !fd->promo_in_flight) {
            if (fd->promo_record) {
                fd->promo_record(fd->backend);
            }
            fd->promo_in_flight = true;
            fd->promo_queued = false;
        }
    }
}

bool moe_cache_step_fiddler_layer_ids(
    moe_cache_t *   cache,
    int             slot_idx,
    const int32_t * ids,
    int             top_k,
    bool            do_transfer) {
    if (!cache || slot_idx < 0 || slot_idx >= cache->n_layers || !ids || top_k <= 0 || top_k > MOE_CACHE_MAX_TOPK) {
        return false;
    }
    moe_cache_layer_t * l = &cache->layers[slot_idx];
    if (l->fiddler_dev_idx < 0 || l->fiddler_dev_idx >= cache->n_fiddler_devs) {
        return false;
    }
    moe_cache_fiddler_dev_t * fd = &cache->fiddler_devs[l->fiddler_dev_idx];
    l->decode_steps++;

    // 1. Any slot marked DRAINING on a prior token is guaranteed unused by GPU now -> EMPTY.
    int n_empty = 0;
    for (int s = 0; s < l->n_slots; s++) {
        if (l->slot_state[s] == MOE_SLOT_DRAINING) {
            l->slot_state[s] = MOE_SLOT_EMPTY;
            l->slot_to_exp[s] = -1;
        }
        if (l->slot_state[s] == MOE_SLOT_EMPTY) {
            n_empty++;
        }
    }

    // 2. Tally hits vs misses; misses run on AVX2 CPU with zero PCIe H2D stall.
    int n_misses = 0;
    for (int k = 0; k < top_k; k++) {
        int32_t e = ids[k];
        if (e < 0 || e >= l->n_experts) {
            return false;
        }
        l->exp_freq[e] += 1.0f;
        int32_t s = l->host_slot_map[e];
        if (s >= 0) {
            l->slot_tick[s] = ++l->tick;
            cache->hits++;
        } else {
            cache->misses++;
            l->pending_miss_slots[n_misses] = k;
            l->pending_miss_exps[n_misses] = e;
            n_misses++;
        }
    }
    l->pending_n_misses = n_misses;
    l->pending_top_k = top_k;

    // 3. Background async promotion / decaying-LFU rebalance (only if no promo batch is in flight).
    if (!fd->promo_in_flight) {
        // Track experts already RESIDENT or LOADING so we never duplicate a slot.
        uint8_t stack_busy[512];
        uint8_t * exp_busy = (l->n_experts <= 512)
            ? stack_busy
            : (uint8_t *) calloc((size_t) l->n_experts, sizeof(uint8_t));
        if (exp_busy) {
            if (exp_busy == stack_busy) {
                memset(stack_busy, 0, (size_t) l->n_experts);
            }
            for (int s = 0; s < l->n_slots; s++) {
                if (l->slot_state[s] == MOE_SLOT_RESIDENT || l->slot_state[s] == MOE_SLOT_LOADING) {
                    int32_t e = l->slot_to_exp[s];
                    if (e >= 0 && e < l->n_experts) {
                        exp_busy[e] = 1;
                    }
                }
            }

            if (n_empty > 0) {
                // Warm up the first half of the slab faster (2x budget) when >50% empty.
                int to_promo = fd->promo_budget;
                if (n_empty > l->n_slots / 2 && l->n_slots >= 16) {
                    to_promo *= 2;
                }
                if (to_promo > n_empty) {
                    to_promo = n_empty;
                }
                for (int p = 0; p < to_promo; p++) {
                    // Pick highest-frequency uncached expert (> 0).
                    int best_e = -1;
                    float best_f = 0.0f;
                    for (int e = 0; e < l->n_experts; e++) {
                        if (!exp_busy[e] && l->exp_freq[e] > best_f) {
                            best_f = l->exp_freq[e];
                            best_e = e;
                        }
                    }
                    if (best_e < 0) {
                        break;
                    }
                    int empty_s = -1;
                    for (int s = 0; s < l->n_slots; s++) {
                        if (l->slot_state[s] == MOE_SLOT_EMPTY) {
                            empty_s = s;
                            break;
                        }
                    }
                    if (empty_s < 0) {
                        break;
                    }
                    exp_busy[best_e] = 1;
                    l->slot_state[empty_s] = MOE_SLOT_LOADING;
                    l->slot_to_exp[empty_s] = best_e;
                    l->slot_tick[empty_s] = ++l->tick;
                    fd->promo_queued = true;
                    cache->fiddler_promos++;

                    if (do_transfer && l->backend != NULL && l->copy_set_async != NULL) {
                        for (int m = 0; m < l->n_tensors; m++) {
                            moe_cache_tensor_t * mt = &l->tensors[m];
                            const char * src_ptr = (const char *) mt->host->data + (size_t) best_e * mt->exp_bytes;
                            size_t dst_off = (size_t) empty_s * mt->exp_bytes;
                            l->copy_set_async(l->backend, mt->bank, src_ptr, dst_off, mt->exp_bytes);
                            cache->h2d_bytes += (uint64_t) mt->exp_bytes;
                        }
                        cache->copy_stream_transfers++;
                    }
                }
            } else if ((l->decode_steps % 4u) == 0u) {
                // Slab is full: periodically unmap up to 2 coldest resident experts if significantly
                // hotter uncached experts exist (> 1.25x + 0.5 hysteresis). Drains safely on next token.
                const int max_swaps = (l->n_slots >= 16) ? 2 : 1;
                for (int sw = 0; sw < max_swaps; sw++) {
                    int cand_e = -1;
                    float cand_f = 0.0f;
                    for (int e = 0; e < l->n_experts; e++) {
                        if (!exp_busy[e] && l->exp_freq[e] > cand_f) {
                            cand_f = l->exp_freq[e];
                            cand_e = e;
                        }
                    }
                    if (cand_e < 0) {
                        break;
                    }
                    int victim_s = -1;
                    float victim_f = 0.0f;
                    uint64_t victim_tick = 0;
                    for (int s = 0; s < l->n_slots; s++) {
                        if (l->slot_state[s] != MOE_SLOT_RESIDENT) {
                            continue;
                        }
                        int32_t ve = l->slot_to_exp[s];
                        if (ve < 0 || ve >= l->n_experts) {
                            continue;
                        }
                        // Never evict an expert needed by the current token.
                        bool used_now = false;
                        for (int k = 0; k < top_k; k++) {
                            if (ids[k] == ve) {
                                used_now = true;
                                break;
                            }
                        }
                        if (used_now) {
                            continue;
                        }
                        float f = l->exp_freq[ve];
                        if (victim_s < 0 || f < victim_f || (f == victim_f && l->slot_tick[s] < victim_tick)) {
                            victim_s = s;
                            victim_f = f;
                            victim_tick = l->slot_tick[s];
                        }
                    }
                    if (victim_s >= 0 && cand_f > victim_f * 1.25f + 0.5f) {
                        int32_t ve = l->slot_to_exp[victim_s];
                        l->host_slot_map[ve] = -1;
                        l->slot_state[victim_s] = MOE_SLOT_DRAINING;
                        l->slot_map_dirty = true;
                        exp_busy[cand_e] = 1; // reserve candidate so second swap picks a distinct candidate
                        cache->fiddler_rebalances++;
                    } else {
                        break;
                    }
                }
            }

            if (exp_busy != stack_busy) {
                free(exp_busy);
            }
        }
    }

    // 4. Upload 1 KiB gpu_slot_map directly on main compute stream (never stalls behind moe_copy_stream!).
    if (do_transfer && l->slot_map_dirty && l->backend != NULL && l->gpu_slot_map != NULL) {
        size_t map_bytes = (size_t) l->n_experts * sizeof(int32_t);
        ggml_backend_tensor_set_async(l->backend, l->gpu_slot_map, l->host_slot_map, 0, map_bytes);
        cache->h2d_bytes += (uint64_t) map_bytes;
        l->slot_map_dirty = false;
    }

    return true;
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
    if (l->fiddler_dev_idx >= 0) {
        return moe_cache_step_fiddler_layer_ids(cache, slot_idx, ids, top_k, do_transfer);
    }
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
            l->slot_state[victim] = MOE_SLOT_RESIDENT;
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

void moe_cache_fiddler_stats(
    const moe_cache_t * cache,
    uint64_t *          cpu_misses,
    uint64_t *          promos,
    uint64_t *          rebalances) {
    if (!cache) {
        if (cpu_misses) *cpu_misses = 0;
        if (promos) *promos = 0;
        if (rebalances) *rebalances = 0;
        return;
    }
    if (cpu_misses) *cpu_misses = cache->fiddler_cpu_misses;
    if (promos) *promos = cache->fiddler_promos;
    if (rebalances) *rebalances = cache->fiddler_rebalances;
}
