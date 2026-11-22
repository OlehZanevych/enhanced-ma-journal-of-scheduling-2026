#pragma once
// fitness.h — two-week objective function and the ScheduleIndex.
//
// The objective is the mean of the two weekly objectives of the timetable
// realised in week 1 (weekly + numerator classes) and week 2 (weekly +
// denominator classes):
//
//   f(σ) = 1/2 Σ_{w=1,2} [ β1 Σ_ℓ C_{ℓ,w}^2 + β2 Σ_g C_{g,w}^2 + β3 Σ_a C_{a,w}^2
//                        + β4 Σ_{ℓ,d} W_{ℓ,d,w}^2 + β5 Σ_{g,d} W_{g,d,w}^2 ]
//
// where C_{e,w} is the number of unordered pairs of classes of entity e that
// are held at the same (day, period) in week w, and W_{e,d,w} is the number of
// idle periods (windows) between the first and the last occupied period of
// entity e on day d in week w (computed on the SET of occupied periods).
#include "types.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

static constexpr double B1 = 150, B2 = 100, B3 = 50, B4 = 5, B5 = 20;

// Per-component breakdown of the objective (weighted values) together with
// unweighted counts used for reporting.
struct Components {
    double h1 = 0, h2 = 0, h3 = 0, s4 = 0, s5 = 0;   // weighted, week-averaged
    long   conflict_pairs = 0;   // Σ_w Σ_e C_{e,w}   (lecturer + group + room)
    long   lec_windows = 0;      // Σ_w Σ_{ℓ,d} W_{ℓ,d,w}
    long   grp_windows = 0;      // Σ_w Σ_{g,d} W_{g,d,w}
    double total() const { return h1 + h2 + h3 + s4 + s5; }
    bool   feasible() const { return conflict_pairs == 0; }
};

// ── Bucket index ────────────────────────────────────────────────────────────
// For every entity (lecturer, group, room) and linear timeslot τ = d·n_S + s
// the index keeps
//   * the list of genes placed there (any week pattern), and
//   * the number of classes held there in each of the two weeks.
// All conflict and window queries are week-aware.
struct ScheduleIndex {
    const Problem& p;
    int DS;

    std::vector<std::vector<int>> lec_slot, grp_slot, room_slot;   // [e*DS+τ]
    std::vector<int> lec_cnt, grp_cnt, room_cnt;                   // [(e*DS+τ)*2+w]

    explicit ScheduleIndex(const Problem& prob)
        : p(prob), DS(prob.days * prob.slots) {
        lec_slot .assign((size_t)p.L * DS, {});
        grp_slot .assign((size_t)p.G * DS, {});
        room_slot.assign((size_t)p.A * DS, {});
        lec_cnt  .assign((size_t)p.L * DS * NUM_WEEKS, 0);
        grp_cnt  .assign((size_t)p.G * DS * NUM_WEEKS, 0);
        room_cnt .assign((size_t)p.A * DS * NUM_WEEKS, 0);
    }

    int ts(int d, int s) const { return d * p.slots + s; }
    int cell(int e, int t) const { return e * DS + t; }
    int cnt_idx(int e, int t, int w) const { return (e * DS + t) * NUM_WEEKS + w; }

    void clear() {
        for (auto& b : lec_slot)  b.clear();
        for (auto& b : grp_slot)  b.clear();
        for (auto& b : room_slot) b.clear();
        std::fill(lec_cnt.begin(),  lec_cnt.end(),  0);
        std::fill(grp_cnt.begin(),  grp_cnt.end(),  0);
        std::fill(room_cnt.begin(), room_cnt.end(), 0);
    }

    void insert(int i, const Gene& g) {
        const int t = ts(g.day, g.slot), m = week_mask(g.freq);
        const int l = p.req_lecturer[g.req];
        lec_slot[cell(l, t)].push_back(i);
        room_slot[cell(g.room, t)].push_back(i);
        for (int gr : p.req_groups[g.req]) grp_slot[cell(gr, t)].push_back(i);
        for (int w = 0; w < NUM_WEEKS; ++w) {
            if (!(m >> w & 1)) continue;
            ++lec_cnt[cnt_idx(l, t, w)];
            ++room_cnt[cnt_idx(g.room, t, w)];
            for (int gr : p.req_groups[g.req]) ++grp_cnt[cnt_idx(gr, t, w)];
        }
    }

    void remove(int i, const Gene& g) {
        const int t = ts(g.day, g.slot), m = week_mask(g.freq);
        const int l = p.req_lecturer[g.req];
        auto rm = [](std::vector<int>& v, int x) {
            auto it = std::find(v.begin(), v.end(), x);
            assert(it != v.end() && "gene not present in index bucket");
            *it = v.back(); v.pop_back();
        };
        rm(lec_slot[cell(l, t)], i);
        rm(room_slot[cell(g.room, t)], i);
        for (int gr : p.req_groups[g.req]) rm(grp_slot[cell(gr, t)], i);
        for (int w = 0; w < NUM_WEEKS; ++w) {
            if (!(m >> w & 1)) continue;
            --lec_cnt[cnt_idx(l, t, w)];
            --room_cnt[cnt_idx(g.room, t, w)];
            for (int gr : p.req_groups[g.req]) --grp_cnt[cnt_idx(gr, t, w)];
        }
    }

    void build(const Schedule& s) {
        clear();
        for (int i = 0; i < (int)s.size(); ++i) insert(i, s[i]);
    }

    // ov(i): Σ over the weeks in which gene i is held of the number of OTHER
    // classes sharing its lecturer, one of its groups, or its room at its
    // timeslot in that week. ov(i) = 0  <=>  gene i is in no hard conflict.
    int overlap(const Schedule& s, int i) const {
        const Gene& g = s[i];
        const int t = ts(g.day, g.slot), m = week_mask(g.freq);
        const int l = p.req_lecturer[g.req];
        int ov = 0;
        for (int w = 0; w < NUM_WEEKS; ++w) {
            if (!(m >> w & 1)) continue;
            ov += lec_cnt[cnt_idx(l, t, w)] - 1;
            ov += room_cnt[cnt_idx(g.room, t, w)] - 1;
            for (int gr : p.req_groups[g.req]) ov += grp_cnt[cnt_idx(gr, t, w)] - 1;
        }
        return ov;
    }

    // Overlap that requirement `req` would have at a placement, assuming the
    // corresponding gene is currently NOT in the index. Split into the
    // lecturer+group part (room independent) and the room part.
    int base_overlap_at(int req, int d, int s, int m) const {
        const int t = ts(d, s), l = p.req_lecturer[req];
        int ov = 0;
        for (int w = 0; w < NUM_WEEKS; ++w) {
            if (!(m >> w & 1)) continue;
            ov += lec_cnt[cnt_idx(l, t, w)];
            for (int gr : p.req_groups[req]) ov += grp_cnt[cnt_idx(gr, t, w)];
        }
        return ov;
    }
    int room_overlap_at(int room, int d, int s, int m) const {
        const int t = ts(d, s);
        int ov = 0;
        for (int w = 0; w < NUM_WEEKS; ++w)
            if (m >> w & 1) ov += room_cnt[cnt_idx(room, t, w)];
        return ov;
    }

    // Number of windows of entity e on day d in week w (0 if the day is empty).
    int windows(const std::vector<int>& cnt, int e, int d, int w) const {
        int first = -1, last = -1, occupied = 0;
        for (int s = 0; s < p.slots; ++s)
            if (cnt[cnt_idx(e, ts(d, s), w)] > 0) {
                if (first < 0) first = s;
                last = s; ++occupied;
            }
        return occupied == 0 ? 0 : (last - first + 1 - occupied);
    }

    // Weighted, week-averaged soft cost of the lecturer and groups of `req` on
    // day d: 1/2 Σ_w [β4 W_{ℓ,d,w}^2 + β5 Σ_g W_{g,d,w}^2].
    double soft_cost_day(int req, int d) const {
        const int l = p.req_lecturer[req];
        double c = 0;
        for (int w = 0; w < NUM_WEEKS; ++w) {
            int wl = windows(lec_cnt, l, d, w);
            c += B4 * wl * wl;
            for (int gr : p.req_groups[req]) {
                int wg = windows(grp_cnt, gr, d, w);
                c += B5 * wg * wg;
            }
        }
        return 0.5 * c;
    }
};

// ── Global objective ────────────────────────────────────────────────────────
// Builds the index from s and returns the component breakdown.
inline Components evaluate(const Schedule& s, const Problem& p, ScheduleIndex& idx) {
    idx.build(s);
    Components c;
    double h1 = 0, h2 = 0, h3 = 0, s4 = 0, s5 = 0;
    auto pairs = [](int n) { return n > 1 ? (long)n * (n - 1) / 2 : 0L; };

    for (int w = 0; w < NUM_WEEKS; ++w) {
        for (int l = 0; l < p.L; ++l) {
            long cnt = 0;
            for (int t = 0; t < idx.DS; ++t) cnt += pairs(idx.lec_cnt[idx.cnt_idx(l, t, w)]);
            h1 += (double)cnt * cnt; c.conflict_pairs += cnt;
            for (int d = 0; d < p.days; ++d) {
                int win = idx.windows(idx.lec_cnt, l, d, w);
                s4 += (double)win * win; c.lec_windows += win;
            }
        }
        for (int g = 0; g < p.G; ++g) {
            long cnt = 0;
            for (int t = 0; t < idx.DS; ++t) cnt += pairs(idx.grp_cnt[idx.cnt_idx(g, t, w)]);
            h2 += (double)cnt * cnt; c.conflict_pairs += cnt;
            for (int d = 0; d < p.days; ++d) {
                int win = idx.windows(idx.grp_cnt, g, d, w);
                s5 += (double)win * win; c.grp_windows += win;
            }
        }
        for (int a = 0; a < p.A; ++a) {
            long cnt = 0;
            for (int t = 0; t < idx.DS; ++t) cnt += pairs(idx.room_cnt[idx.cnt_idx(a, t, w)]);
            h3 += (double)cnt * cnt; c.conflict_pairs += cnt;
        }
    }
    c.h1 = 0.5 * B1 * h1; c.h2 = 0.5 * B2 * h2; c.h3 = 0.5 * B3 * h3;
    c.s4 = 0.5 * B4 * s4; c.s5 = 0.5 * B5 * s5;
    return c;
}

inline double objective(const Schedule& s, const Problem& p, ScheduleIndex& idx) {
    return evaluate(s, p, idx).total();
}

// ── Local gene-ranking surrogate ────────────────────────────────────────────
// f_loc(i) = 1/2 Σ_{w ∈ W(i)} [ β1 n_ℓ^2 + β2 Σ_g n_g^2 + β3 n_a^2
//                              + β4 W_{ℓ,d_i,w}^2 + β5 Σ_g W_{g,d_i,w}^2 ]
// where W(i) are the weeks in which gene i is held and n_e is the number of
// OTHER classes of entity e at the timeslot of gene i in week w. It is a
// heuristic used to rank genes (mutation, crossover); it is not the exact
// marginal contribution of gene i to f.
inline double local_objective(const Schedule& s, int i,
                              const Problem& p, const ScheduleIndex& idx) {
    const Gene& g = s[i];
    const int t = idx.ts(g.day, g.slot), m = week_mask(g.freq);
    const int l = p.req_lecturer[g.req];
    double v = 0;
    for (int w = 0; w < NUM_WEEKS; ++w) {
        if (!(m >> w & 1)) continue;
        double nl = idx.lec_cnt[idx.cnt_idx(l, t, w)] - 1;
        double na = idx.room_cnt[idx.cnt_idx(g.room, t, w)] - 1;
        v += B1 * nl * nl + B3 * na * na;
        int wl = idx.windows(idx.lec_cnt, l, g.day, w);
        v += B4 * wl * wl;
        for (int gr : p.req_groups[g.req]) {
            double ng = idx.grp_cnt[idx.cnt_idx(gr, t, w)] - 1;
            int wg = idx.windows(idx.grp_cnt, gr, g.day, w);
            v += B2 * ng * ng + B5 * wg * wg;
        }
    }
    return 0.5 * v;
}

// Soft (window) part of the local surrogate; used to pick Phase-2 genes.
inline double local_soft_cost(const Schedule& s, int i,
                              const Problem& p, const ScheduleIndex& idx) {
    const Gene& g = s[i];
    const int m = week_mask(g.freq);
    const int l = p.req_lecturer[g.req];
    double v = 0;
    for (int w = 0; w < NUM_WEEKS; ++w) {
        if (!(m >> w & 1)) continue;
        int wl = idx.windows(idx.lec_cnt, l, g.day, w);
        v += B4 * wl * wl;
        for (int gr : p.req_groups[g.req]) {
            int wg = idx.windows(idx.grp_cnt, gr, g.day, w);
            v += B5 * wg * wg;
        }
    }
    return 0.5 * v;
}
