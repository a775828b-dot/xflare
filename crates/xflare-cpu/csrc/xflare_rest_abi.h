// SPDX-License-Identifier: Apache-2.0
// XFlare v0.8.0 Self-Contained Host Pageable-Memory REST Dual-Corpus Suffix Index C ABI
// Compiled statically via crates/xflare-cpu/build.rs (zero external .so, zero VmLck).
#ifndef XFLARE_REST_ABI_H
#define XFLARE_REST_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define XFLARE_REST_MIN_BYTES          (256ULL * 1024ULL * 1024ULL)
#define XFLARE_REST_MAX_BYTES          (512ULL * 1024ULL * 1024ULL)
#define XFLARE_REST_DEFAULT_BYTES      (288ULL * 1024ULL * 1024ULL)
#define XFLARE_REST_MIN_NGRAM          6
#define XFLARE_REST_MAX_CHAIN          16

typedef enum xflare_rest_status_e {
    XFLARE_REST_OK            = 0,
    XFLARE_REST_ERR_ARG       = -1,
    XFLARE_REST_ERR_OOM       = -2,
    XFLARE_REST_ERR_INVARIANT = -3
} xflare_rest_status_t;

typedef enum xflare_rest_source_e {
    XFLARE_REST_SRC_NONE        = 0,
    XFLARE_REST_SRC_REPO        = 1,
    XFLARE_REST_SRC_SESSION_OUT = 2
} xflare_rest_source_t;

typedef struct xflare_rest_config_s {
    uint64_t target_pageable_bytes; /* 256..512 MiB (0 uses XFLARE_REST_DEFAULT_BYTES) */
    uint32_t max_repo_tokens;       /* 0 -> auto (~2M tokens) */
    uint32_t max_session_tokens;    /* 0 -> auto (~512K tokens) */
    int32_t  min_ngram_len;         /* >= 6 (default 6) */
    float    min_uniqueness;        /* [0, 1], default 0.75f */
} xflare_rest_config_t;

typedef struct xflare_rest_hit_s {
    int32_t  matched;
    int32_t  source_corpus;
    int32_t  lcs_len;
    int32_t  valid_k;
    int32_t  bridge_offset;
    float    uniqueness_score;
    int32_t  tokens[XFLARE_REST_MAX_CHAIN];
    uint64_t query_elapsed_ns;
} xflare_rest_hit_t;

typedef struct xflare_rest_stats_s {
    uint64_t pageable_allocated_bytes; /* [256 MiB, 512 MiB] */
    int64_t  vmlck_delta_bytes;        /* HARD INVARIANT: 0 (zero mlock / pinned RAM) */
    uint64_t repo_tokens_indexed;
    uint64_t session_tokens_indexed;
    uint64_t total_queries;
    uint64_t repo_hits;
    uint64_t session_hits;
    uint64_t ambiguous_rejects;
    uint64_t last_query_ns;
    double   avg_query_us;
} xflare_rest_stats_t;

typedef struct xflare_rest_engine_s xflare_rest_engine_t;

xflare_rest_status_t xflare_rest_create(
    const xflare_rest_config_t* cfg,
    xflare_rest_engine_t** out_eng
);

void xflare_rest_destroy(xflare_rest_engine_t* eng);

xflare_rest_status_t xflare_rest_load_repo_tokens(
    xflare_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens
);

xflare_rest_status_t xflare_rest_append_session_tokens(
    xflare_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens,
    int32_t insert_boundary_sentinel
);

xflare_rest_status_t xflare_rest_reset_session(xflare_rest_engine_t* eng);

xflare_rest_status_t xflare_rest_query(
    xflare_rest_engine_t* eng,
    const int32_t* ctx_history,
    size_t ctx_len,
    int32_t next_pending,
    const int32_t* bridge_tokens,
    int32_t num_bridge_tokens,
    xflare_rest_hit_t* out_hit
);

xflare_rest_status_t xflare_rest_get_stats(
    const xflare_rest_engine_t* eng,
    xflare_rest_stats_t* out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* XFLARE_REST_ABI_H */
