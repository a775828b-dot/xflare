// SPDX-License-Identifier: Apache-2.0
// XFlare v0.8.0 Host Pageable-Memory REST Dual-Corpus Suffix Index (`256-512 MiB`, `0 VmLck`)
//   - Corpus 1: Workspace Repository Corpus (static/reloadable cross-file token suffix automaton + 6-gram jump table)
//   - Corpus 2: Cross-Turn / Self-Correction Session Output Corpus (streaming O(Delta-N) append)
//   - Enforces >= 6-gram uniqueness scoring, conflicting-continuation ambiguity rejection,
//     optional 1..3-token edit-bridge probing, and thread-safe shared-read concurrency for c=1..24.

#include "xflare_rest_abi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <vector>

namespace {

static inline uint64_t read_self_vmlck_bytes() {
    std::ifstream ifs("/proc/self/status");
    if (!ifs.is_open()) return 0ULL;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.compare(0, 6, "VmLck:") == 0) {
            const char* p = line.c_str() + 6;
            while (*p == ' ' || *p == '\t') ++p;
            unsigned long long kb = std::strtoull(p, nullptr, 10);
            return static_cast<uint64_t>(kb) * 1024ULL;
        }
    }
    return 0ULL;
}

static inline uint64_t mix64_rest(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t hash_6gram_rest(
    int32_t t0, int32_t t1, int32_t t2, int32_t t3, int32_t t4, int32_t t5
) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    h = mix64_rest(h ^ static_cast<uint32_t>(t0));
    h = mix64_rest(h ^ static_cast<uint32_t>(t1));
    h = mix64_rest(h ^ static_cast<uint32_t>(t2));
    h = mix64_rest(h ^ static_cast<uint32_t>(t3));
    h = mix64_rest(h ^ static_cast<uint32_t>(t4));
    h = mix64_rest(h ^ static_cast<uint32_t>(t5));
    return h;
}

struct RestSamNode {
    uint32_t len;
    int32_t  link;
    uint32_t latest_pos;
    uint32_t prev_pos;
    int32_t  e0_tok;
    uint32_t e0_nxt;
};
static_assert(sizeof(RestSamNode) == 24, "RestSamNode must be 24 bytes");

// 8-byte packed overflow transition bucket:
// bits [63..41]: (state + 1) up to 8,388,607 (23 bits)
// bits [40..23]: tok in [0..262,143] (18 bits, covers DS4.1 129,280 & GLM-5.4 154,880)
// bits [22..0] : target state in [1..8,388,607] (23 bits)
static inline uint64_t pack_rest_edge(uint32_t state, uint32_t tok, uint32_t target) {
    return (static_cast<uint64_t>(state + 1u) << 41) |
           ((static_cast<uint64_t>(tok) & 0x3FFFFULL) << 23) |
           (static_cast<uint64_t>(target) & 0x7FFFFFULL);
}

static inline bool match_rest_edge(uint64_t entry, uint32_t state, uint32_t tok, uint32_t& out_target) {
    const uint64_t want_hi = (static_cast<uint64_t>(state + 1u) << 41) |
                             ((static_cast<uint64_t>(tok) & 0x3FFFFULL) << 23);
    if ((entry & 0xFFFFFFFFFF800000ULL) == want_hi) {
        out_target = static_cast<uint32_t>(entry & 0x7FFFFFULL);
        return true;
    }
    return false;
}

class PageableCorpusIndex {
public:
    void allocate_fixed(
        uint32_t max_tokens,
        uint32_t edge_ht_pow2,
        uint32_t ht6_buckets_pow2
    ) {
        max_tokens_ = max_tokens;
        max_nodes_ = max_tokens * 2u + 4u;
        edge_ht_size_ = 1u << edge_ht_pow2;
        edge_ht_mask_ = edge_ht_size_ - 1u;
        ht6_buckets_ = 1u << ht6_buckets_pow2;
        ht6_mask_ = ht6_buckets_ - 1u;

        // Allocate strictly via ordinary pageable std::vector (zero mlock / zero HugePages)
        history_.assign(max_tokens_, -1);
        nodes_.assign(max_nodes_, RestSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, -1, 0u});
        edges_.assign(edge_ht_size_, 0ULL);
        ht6_.assign(static_cast<size_t>(ht6_buckets_) * 4u, 0xFFFFFFFFu);
        reset();
    }

    uint64_t allocated_bytes() const {
        return static_cast<uint64_t>(history_.capacity()) * sizeof(int32_t) +
               static_cast<uint64_t>(nodes_.capacity()) * sizeof(RestSamNode) +
               static_cast<uint64_t>(edges_.capacity()) * sizeof(uint64_t) +
               static_cast<uint64_t>(ht6_.capacity()) * sizeof(uint32_t);
    }

    uint32_t size() const { return len_; }

    void reset() {
        if (edge_count_ > 0) {
            std::fill(edges_.begin(), edges_.end(), 0ULL);
            edge_count_ = 0;
        }
        if (len_ > 0) {
            std::fill(ht6_.begin(), ht6_.end(), 0xFFFFFFFFu);
        }
        len_ = 0;
        node_cnt_ = 1;
        nodes_[0] = RestSamNode{0u, -1, 0xFFFFFFFFu, 0xFFFFFFFFu, -1, 0u};
        last_ = 0;
        run_valid_ = 0;
    }

    void push_boundary() {
        if (len_ >= max_tokens_) {
            compact_keep_half();
        }
        history_[len_++] = -1;
        last_ = 0;
        run_valid_ = 0;
    }

    void push_token(int32_t tok) {
        if (tok < 0 || tok >= 262144) {
            push_boundary();
            return;
        }
        if (len_ + 2u >= max_tokens_ || node_cnt_ + 4u >= max_nodes_ ||
            edge_count_ >= (edge_ht_size_ * 5u / 8u)) {
            compact_keep_half();
        }
        push_token_inner(tok);
    }

    struct CandidateEval {
        bool     found;
        bool     ambiguous;
        int32_t  lcs_len;
        int32_t  valid_k;
        float    uniqueness;
        int32_t  tokens[XFLARE_REST_MAX_CHAIN];
    };

    CandidateEval query_suffix(
        const int32_t* tail,
        size_t tail_len,
        int32_t min_ngram,
        float min_uniqueness
    ) const {
        CandidateEval res{};
        res.found = false;
        res.ambiguous = false;
        if (len_ < static_cast<uint32_t>(min_ngram + 1) ||
            tail_len < static_cast<size_t>(min_ngram)) {
            return res;
        }
        for (int32_t i = 1; i <= min_ngram; ++i) {
            if (tail[tail_len - static_cast<size_t>(i)] < 0) {
                return res;
            }
        }

        uint32_t cand_pos[8];
        int32_t  n_cands = 0;
        auto add_cand = [&](uint32_t pos) {
            if (pos == 0xFFFFFFFFu || pos + 1u >= len_) return;
            if (history_[pos + 1u] < 0) return;
            for (int32_t i = 0; i < n_cands; ++i) {
                if (cand_pos[i] == pos) return;
            }
            if (n_cands < 8) {
                cand_pos[n_cands++] = pos;
            }
        };

        if (tail_len >= 6) {
            const uint64_t h6 = hash_6gram_rest(
                tail[tail_len - 6], tail[tail_len - 5], tail[tail_len - 4],
                tail[tail_len - 3], tail[tail_len - 2], tail[tail_len - 1]
            );
            const size_t bkt = static_cast<size_t>(h6 & ht6_mask_) * 4u;
            for (size_t w = 0; w < 4; ++w) {
                const uint32_t p = ht6_[bkt + w];
                if (p != 0xFFFFFFFFu && p >= 5u && p + 1u < len_) {
                    if (history_[p]     == tail[tail_len - 1] &&
                        history_[p - 1] == tail[tail_len - 2] &&
                        history_[p - 2] == tail[tail_len - 3] &&
                        history_[p - 3] == tail[tail_len - 4] &&
                        history_[p - 4] == tail[tail_len - 5] &&
                        history_[p - 5] == tail[tail_len - 6]) {
                        add_cand(p);
                    }
                }
            }
        }

        const size_t walk_win = std::min<size_t>(tail_len, 48u);
        const size_t walk_start = tail_len - walk_win;
        int32_t st = 0;
        int32_t cur_match = 0;
        for (size_t i = walk_start; i < tail_len; ++i) {
            const int32_t ch = tail[i];
            if (ch < 0 || ch >= 262144) {
                st = 0;
                cur_match = 0;
                continue;
            }
            while (st > 0 && get_edge(static_cast<uint32_t>(st), ch) == 0u) {
                st = nodes_[static_cast<size_t>(st)].link;
                cur_match = (st >= 0) ? static_cast<int32_t>(nodes_[static_cast<size_t>(st)].len) : 0;
            }
            if (st < 0) {
                st = 0;
                cur_match = 0;
            }
            const uint32_t nxt = get_edge(static_cast<uint32_t>(st), ch);
            if (nxt != 0u) {
                st = static_cast<int32_t>(nxt);
                ++cur_match;
            } else {
                st = 0;
                cur_match = 0;
            }
        }
        if (st > 0 && cur_match >= min_ngram) {
            int32_t u = st;
            int32_t hops = 0;
            while (u > 0 && hops < 4) {
                const RestSamNode& nd = nodes_[static_cast<size_t>(u)];
                if (static_cast<int32_t>(nd.len) < min_ngram) break;
                add_cand(nd.latest_pos);
                add_cand(nd.prev_pos);
                u = nd.link;
                ++hops;
            }
        }

        if (n_cands == 0) {
            return res;
        }

        int32_t cand_lcs[8];
        int32_t best_idx = -1;
        int32_t best_lcs = 0;
        uint32_t best_pos = 0;
        for (int32_t c = 0; c < n_cands; ++c) {
            const uint32_t p = cand_pos[c];
            const size_t max_back = std::min<size_t>({static_cast<size_t>(p) + 1u, tail_len, 128u});
            size_t lcs = 0;
            while (lcs < max_back) {
                const int32_t a = history_[p - static_cast<uint32_t>(lcs)];
                const int32_t b = tail[tail_len - 1u - lcs];
                if (a < 0 || a != b) break;
                ++lcs;
            }
            cand_lcs[c] = static_cast<int32_t>(lcs);
            if (cand_lcs[c] >= min_ngram) {
                if (cand_lcs[c] > best_lcs || (cand_lcs[c] == best_lcs && p > best_pos)) {
                    best_lcs = cand_lcs[c];
                    best_pos = p;
                    best_idx = c;
                }
            }
        }

        if (best_idx < 0 || best_lcs < min_ngram) {
            return res;
        }

        int32_t max_k = static_cast<int32_t>(std::min<uint32_t>(len_ - 1u - best_pos, 15u));
        int32_t valid_k = 0;
        for (int32_t k = 0; k < max_k; ++k) {
            const int32_t t = history_[best_pos + 1u + static_cast<uint32_t>(k)];
            if (t < 0) break;
            res.tokens[valid_k++] = t;
        }
        if (valid_k < 1) {
            return res;
        }

        int32_t peer_equal_count = 0;
        int32_t consensus_k = valid_k;
        bool hard_conflict = false;
        for (int32_t c = 0; c < n_cands; ++c) {
            if (c == best_idx || cand_lcs[c] < min_ngram) continue;
            if (cand_lcs[c] + 1 >= best_lcs) {
                ++peer_equal_count;
                const uint32_t op = cand_pos[c];
                const int32_t omax = static_cast<int32_t>(std::min<uint32_t>(len_ - 1u - op, static_cast<uint32_t>(consensus_k)));
                int32_t same = 0;
                while (same < omax) {
                    const int32_t ot = history_[op + 1u + static_cast<uint32_t>(same)];
                    if (ot < 0 || ot != res.tokens[same]) break;
                    ++same;
                }
                if (same < 2) {
                    hard_conflict = true;
                    break;
                }
                consensus_k = std::min(consensus_k, same);
            }
        }

        if (hard_conflict) {
            res.ambiguous = true;
            res.uniqueness = 0.25f;
            return res;
        }

        float uniq = 1.0f;
        if (peer_equal_count > 0) {
            uniq = std::min(0.95f, 0.78f + 0.03f * static_cast<float>(consensus_k));
            valid_k = consensus_k;
        } else if (n_cands > 1) {
            uniq = std::min(0.99f, 0.82f + 0.02f * static_cast<float>(best_lcs - min_ngram));
        } else {
            uniq = std::min(1.0f, 0.88f + 0.02f * static_cast<float>(best_lcs - min_ngram));
        }

        if (uniq < min_uniqueness) {
            res.ambiguous = true;
            res.uniqueness = uniq;
            return res;
        }

        res.found = true;
        res.lcs_len = best_lcs;
        res.valid_k = valid_k;
        res.uniqueness = uniq;
        return res;
    }

private:
    uint32_t ht_get(uint32_t state, int32_t tok) const {
        const uint32_t utok = static_cast<uint32_t>(tok);
        const uint64_t probe_key = (static_cast<uint64_t>(state + 1u) << 32) | utok;
        uint32_t idx = static_cast<uint32_t>(mix64_rest(probe_key)) & edge_ht_mask_;
        for (;;) {
            const uint64_t ent = edges_[idx];
            if (ent == 0ULL) return 0u;
            uint32_t tgt = 0u;
            if (match_rest_edge(ent, state, utok, tgt)) return tgt;
            idx = (idx + 1u) & edge_ht_mask_;
        }
    }

    void ht_set(uint32_t state, int32_t tok, uint32_t target) {
        const uint32_t utok = static_cast<uint32_t>(tok);
        const uint64_t packed = pack_rest_edge(state, utok, target);
        const uint64_t probe_key = (static_cast<uint64_t>(state + 1u) << 32) | utok;
        uint32_t idx = static_cast<uint32_t>(mix64_rest(probe_key)) & edge_ht_mask_;
        for (;;) {
            const uint64_t ent = edges_[idx];
            if (ent == 0ULL) {
                edges_[idx] = packed;
                ++edge_count_;
                return;
            }
            uint32_t dummy = 0u;
            if (match_rest_edge(ent, state, utok, dummy)) {
                edges_[idx] = packed;
                return;
            }
            idx = (idx + 1u) & edge_ht_mask_;
        }
    }

    uint32_t get_edge(uint32_t state, int32_t tok) const {
        const RestSamNode& n = nodes_[state];
        if (n.e0_tok == tok) return n.e0_nxt;
        if (n.e0_tok < 0) return 0u;
        return ht_get(state, tok);
    }

    void set_edge(uint32_t state, int32_t tok, uint32_t target) {
        RestSamNode& n = nodes_[state];
        if (n.e0_tok == tok || n.e0_tok < 0) {
            n.e0_tok = tok;
            n.e0_nxt = target;
            return;
        }
        ht_set(state, tok, target);
    }

    void record_pos(int32_t st, uint32_t pos) {
        int hops = 0;
        while (st > 0 && hops < 8) {
            RestSamNode& n = nodes_[static_cast<size_t>(st)];
            if (n.latest_pos == pos) break;
            n.prev_pos = n.latest_pos;
            n.latest_pos = pos;
            st = n.link;
            ++hops;
        }
    }

    void copy_overflow_edges(uint32_t q, uint32_t clone_id) {
        if (edge_count_ == 0) return;
        const RestSamNode qn = nodes_[q];
        const uint32_t occs[2] = {qn.latest_pos, qn.prev_pos};
        for (uint32_t occ : occs) {
            if (occ != 0xFFFFFFFFu && occ + 1u < len_) {
                const int32_t nxt_tok = history_[occ + 1u];
                if (nxt_tok >= 0 && nxt_tok != qn.e0_tok) {
                    const uint32_t tgt = ht_get(q, nxt_tok);
                    if (tgt != 0u) {
                        ht_set(clone_id, nxt_tok, tgt);
                    }
                }
            }
        }
    }

    void compact_keep_half() {
        const uint32_t keep = len_ / 2u;
        std::vector<int32_t> tail(history_.begin() + (len_ - keep), history_.begin() + len_);
        reset();
        for (int32_t t : tail) {
            if (t < 0) push_boundary();
            else push_token_inner(t);
        }
    }

    void push_token_inner(int32_t tok) {
        const uint32_t pos = len_++;
        history_[pos] = tok;
        ++run_valid_;

        if (run_valid_ >= 6u && pos >= 5u) {
            const uint64_t h6 = hash_6gram_rest(
                history_[pos - 5u], history_[pos - 4u], history_[pos - 3u],
                history_[pos - 2u], history_[pos - 1u], tok
            );
            const size_t bkt = static_cast<size_t>(h6 & ht6_mask_) * 4u;
            ht6_[bkt + 3] = ht6_[bkt + 2];
            ht6_[bkt + 2] = ht6_[bkt + 1];
            ht6_[bkt + 1] = ht6_[bkt + 0];
            ht6_[bkt + 0] = pos;
        }

        const uint32_t cur = node_cnt_++;
        nodes_[cur] = RestSamNode{
            nodes_[last_].len + 1u,
            0,
            pos,
            0xFFFFFFFFu,
            -1,
            0u
        };

        int32_t p = static_cast<int32_t>(last_);
        while (p >= 0 && get_edge(static_cast<uint32_t>(p), tok) == 0u) {
            set_edge(static_cast<uint32_t>(p), tok, cur);
            p = nodes_[static_cast<size_t>(p)].link;
        }
        if (p < 0) {
            nodes_[cur].link = 0;
        } else {
            const uint32_t pu = static_cast<uint32_t>(p);
            const uint32_t q = get_edge(pu, tok);
            const uint32_t p_len = nodes_[pu].len;
            const uint32_t q_len = nodes_[q].len;
            if (p_len + 1u == q_len) {
                nodes_[cur].link = static_cast<int32_t>(q);
                record_pos(static_cast<int32_t>(q), pos);
            } else {
                const uint32_t clone_id = node_cnt_++;
                const RestSamNode qn = nodes_[q];
                nodes_[clone_id] = RestSamNode{
                    p_len + 1u,
                    qn.link,
                    pos,
                    qn.latest_pos,
                    qn.e0_tok,
                    qn.e0_nxt
                };
                if (qn.e0_tok >= 0) {
                    copy_overflow_edges(q, clone_id);
                }
                while (p >= 0 && get_edge(static_cast<uint32_t>(p), tok) == q) {
                    set_edge(static_cast<uint32_t>(p), tok, clone_id);
                    p = nodes_[static_cast<size_t>(p)].link;
                }
                nodes_[q].link = static_cast<int32_t>(clone_id);
                nodes_[cur].link = static_cast<int32_t>(clone_id);
                record_pos(static_cast<int32_t>(clone_id), pos);
            }
        }
        last_ = cur;
    }

    uint32_t max_tokens_ = 0;
    uint32_t max_nodes_ = 0;
    uint32_t edge_ht_size_ = 0;
    uint32_t edge_ht_mask_ = 0;
    uint32_t ht6_buckets_ = 0;
    uint32_t ht6_mask_ = 0;

    uint32_t len_ = 0;
    uint32_t node_cnt_ = 0;
    uint32_t edge_count_ = 0;
    uint32_t last_ = 0;
    uint32_t run_valid_ = 0;

    std::vector<int32_t>     history_;
    std::vector<RestSamNode> nodes_;
    std::vector<uint64_t>    edges_;
    std::vector<uint32_t>    ht6_;
};

} // namespace

struct xflare_rest_engine_s {
    mutable std::shared_mutex rw_mu;
    PageableCorpusIndex repo_idx;
    PageableCorpusIndex sess_idx;
    int32_t  min_ngram_len = XFLARE_REST_MIN_NGRAM;
    float    min_uniqueness = 0.75f;
    uint64_t pageable_bytes = 0;
    int64_t  vmlck_delta_bytes = 0;

    std::atomic<uint64_t> total_queries{0};
    std::atomic<uint64_t> repo_hits{0};
    std::atomic<uint64_t> session_hits{0};
    std::atomic<uint64_t> ambiguous_rejects{0};
    std::atomic<uint64_t> last_query_ns{0};
    std::atomic<uint64_t> total_query_ns{0};
};

extern "C" {

xflare_rest_status_t xflare_rest_create(
    const xflare_rest_config_t* cfg,
    xflare_rest_engine_t** out_eng
) {
    if (!out_eng) return XFLARE_REST_ERR_ARG;
    *out_eng = nullptr;

    uint64_t target_bytes = (cfg && cfg->target_pageable_bytes > 0)
        ? cfg->target_pageable_bytes
        : XFLARE_REST_DEFAULT_BYTES;
    if (target_bytes < XFLARE_REST_MIN_BYTES || target_bytes > XFLARE_REST_MAX_BYTES) {
        return XFLARE_REST_ERR_ARG;
    }

    const uint64_t vmlck_before = read_self_vmlck_bytes();
    auto* eng = new (std::nothrow) xflare_rest_engine_s();
    if (!eng) return XFLARE_REST_ERR_OOM;

    if (cfg) {
        eng->min_ngram_len = std::max<int32_t>(XFLARE_REST_MIN_NGRAM, cfg->min_ngram_len);
        eng->min_uniqueness = (cfg->min_uniqueness > 0.0f && cfg->min_uniqueness <= 1.0f)
            ? cfg->min_uniqueness
            : 0.75f;
    }

    const bool large_tier = (target_bytes >= 420ULL * 1024ULL * 1024ULL);
    const uint32_t repo_toks = (cfg && cfg->max_repo_tokens >= 262144u)
        ? cfg->max_repo_tokens
        : (large_tier ? 3145728u : 2097152u);
    const uint32_t sess_toks = (cfg && cfg->max_session_tokens >= 131072u)
        ? cfg->max_session_tokens
        : (large_tier ? 1048576u : 524288u);

    try {
        eng->repo_idx.allocate_fixed(repo_toks, 23u, 21u);
        eng->sess_idx.allocate_fixed(sess_toks, large_tier ? 22u : 21u, 21u);
    } catch (...) {
        delete eng;
        return XFLARE_REST_ERR_OOM;
    }

    const uint64_t vmlck_after = read_self_vmlck_bytes();
    eng->pageable_bytes = eng->repo_idx.allocated_bytes() + eng->sess_idx.allocated_bytes();
    eng->vmlck_delta_bytes = static_cast<int64_t>(vmlck_after) - static_cast<int64_t>(vmlck_before);

    if (eng->pageable_bytes < XFLARE_REST_MIN_BYTES ||
        eng->pageable_bytes > XFLARE_REST_MAX_BYTES ||
        eng->vmlck_delta_bytes != 0) {
        delete eng;
        return XFLARE_REST_ERR_INVARIANT;
    }

    *out_eng = eng;
    return XFLARE_REST_OK;
}

void xflare_rest_destroy(xflare_rest_engine_t* eng) {
    delete eng;
}

xflare_rest_status_t xflare_rest_load_repo_tokens(
    xflare_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens
) {
    if (!eng || (!tokens && num_tokens > 0)) return XFLARE_REST_ERR_ARG;
    std::unique_lock<std::shared_mutex> lk(eng->rw_mu);
    eng->repo_idx.reset();
    for (size_t i = 0; i < num_tokens; ++i) {
        eng->repo_idx.push_token(tokens[i]);
    }
    eng->repo_idx.push_boundary();
    return XFLARE_REST_OK;
}

xflare_rest_status_t xflare_rest_append_session_tokens(
    xflare_rest_engine_t* eng,
    const int32_t* tokens,
    size_t num_tokens,
    int32_t insert_boundary_sentinel
) {
    if (!eng || (!tokens && num_tokens > 0)) return XFLARE_REST_ERR_ARG;
    std::unique_lock<std::shared_mutex> lk(eng->rw_mu);
    if (insert_boundary_sentinel && eng->sess_idx.size() > 0) {
        eng->sess_idx.push_boundary();
    }
    for (size_t i = 0; i < num_tokens; ++i) {
        eng->sess_idx.push_token(tokens[i]);
    }
    return XFLARE_REST_OK;
}

xflare_rest_status_t xflare_rest_reset_session(xflare_rest_engine_t* eng) {
    if (!eng) return XFLARE_REST_ERR_ARG;
    std::unique_lock<std::shared_mutex> lk(eng->rw_mu);
    eng->sess_idx.reset();
    return XFLARE_REST_OK;
}

xflare_rest_status_t xflare_rest_query(
    xflare_rest_engine_t* eng,
    const int32_t* ctx_history,
    size_t ctx_len,
    int32_t next_pending,
    const int32_t* bridge_tokens,
    int32_t num_bridge_tokens,
    xflare_rest_hit_t* out_hit
) {
    if (!eng || !out_hit || (!ctx_history && ctx_len > 0)) return XFLARE_REST_ERR_ARG;
    const auto t0 = std::chrono::steady_clock::now();
    std::memset(out_hit, 0, sizeof(*out_hit));

    if (next_pending < 0 || ctx_len + 1u < static_cast<size_t>(eng->min_ngram_len)) {
        const auto t1 = std::chrono::steady_clock::now();
        out_hit->query_elapsed_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
        );
        return XFLARE_REST_OK;
    }

    int32_t local_tail[136];
    const size_t keep_ctx = std::min<size_t>(ctx_len, 128u);
    std::memcpy(local_tail, ctx_history + (ctx_len - keep_ctx), keep_ctx * sizeof(int32_t));
    local_tail[keep_ctx] = next_pending;

    const int32_t max_b = (bridge_tokens != nullptr)
        ? std::clamp<int32_t>(num_bridge_tokens, 0, 3)
        : 0;
    int32_t eff_b = 0;
    for (int32_t b = 0; b < max_b; ++b) {
        if (bridge_tokens[b] < 0) break;
        local_tail[keep_ctx + 1u + static_cast<size_t>(b)] = bridge_tokens[b];
        ++eff_b;
    }

    std::shared_lock<std::shared_mutex> lk(eng->rw_mu);
    bool saw_ambiguous = false;

    for (int32_t b_off = 0; b_off <= eff_b; ++b_off) {
        const size_t cur_len = keep_ctx + 1u + static_cast<size_t>(b_off);
        const auto sess_ev = eng->sess_idx.query_suffix(
            local_tail, cur_len, eng->min_ngram_len, eng->min_uniqueness
        );
        const auto repo_ev = eng->repo_idx.query_suffix(
            local_tail, cur_len, eng->min_ngram_len, eng->min_uniqueness
        );

        saw_ambiguous = saw_ambiguous || sess_ev.ambiguous || repo_ev.ambiguous;

        const PageableCorpusIndex::CandidateEval* chosen = nullptr;
        int32_t chosen_src = XFLARE_REST_SRC_NONE;
        if (sess_ev.found && repo_ev.found) {
            const float sess_score = static_cast<float>(sess_ev.lcs_len) + 0.5f * sess_ev.uniqueness + 0.1f;
            const float repo_score = static_cast<float>(repo_ev.lcs_len) + 0.5f * repo_ev.uniqueness;
            if (sess_score >= repo_score) {
                chosen = &sess_ev;
                chosen_src = XFLARE_REST_SRC_SESSION_OUT;
            } else {
                chosen = &repo_ev;
                chosen_src = XFLARE_REST_SRC_REPO;
            }
        } else if (sess_ev.found) {
            chosen = &sess_ev;
            chosen_src = XFLARE_REST_SRC_SESSION_OUT;
        } else if (repo_ev.found) {
            chosen = &repo_ev;
            chosen_src = XFLARE_REST_SRC_REPO;
        }

        if (chosen != nullptr) {
            out_hit->matched = 1;
            out_hit->source_corpus = chosen_src;
            out_hit->lcs_len = chosen->lcs_len;
            out_hit->valid_k = chosen->valid_k;
            out_hit->bridge_offset = b_off;
            out_hit->uniqueness_score = chosen->uniqueness;
            std::memcpy(out_hit->tokens, chosen->tokens, static_cast<size_t>(chosen->valid_k) * sizeof(int32_t));
            if (chosen_src == XFLARE_REST_SRC_SESSION_OUT) {
                eng->session_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                eng->repo_hits.fetch_add(1, std::memory_order_relaxed);
            }
            break;
        }
    }
    lk.unlock();

    if (!out_hit->matched && saw_ambiguous) {
        eng->ambiguous_rejects.fetch_add(1, std::memory_order_relaxed);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const uint64_t ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()
    );
    out_hit->query_elapsed_ns = ns;
    eng->total_queries.fetch_add(1, std::memory_order_relaxed);
    eng->last_query_ns.store(ns, std::memory_order_relaxed);
    eng->total_query_ns.fetch_add(ns, std::memory_order_relaxed);
    return XFLARE_REST_OK;
}

xflare_rest_status_t xflare_rest_get_stats(
    const xflare_rest_engine_t* eng,
    xflare_rest_stats_t* out_stats
) {
    if (!eng || !out_stats) return XFLARE_REST_ERR_ARG;
    std::shared_lock<std::shared_mutex> lk(eng->rw_mu);
    out_stats->pageable_allocated_bytes = eng->pageable_bytes;
    out_stats->vmlck_delta_bytes = eng->vmlck_delta_bytes;
    out_stats->repo_tokens_indexed = eng->repo_idx.size();
    out_stats->session_tokens_indexed = eng->sess_idx.size();
    const uint64_t q = eng->total_queries.load(std::memory_order_relaxed);
    out_stats->total_queries = q;
    out_stats->repo_hits = eng->repo_hits.load(std::memory_order_relaxed);
    out_stats->session_hits = eng->session_hits.load(std::memory_order_relaxed);
    out_stats->ambiguous_rejects = eng->ambiguous_rejects.load(std::memory_order_relaxed);
    out_stats->last_query_ns = eng->last_query_ns.load(std::memory_order_relaxed);
    const uint64_t tot_ns = eng->total_query_ns.load(std::memory_order_relaxed);
    out_stats->avg_query_us = (q > 0) ? (static_cast<double>(tot_ns) / 1000.0 / static_cast<double>(q)) : 0.0;
    return XFLARE_REST_OK;
}

} // extern "C"
