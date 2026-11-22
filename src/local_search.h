#pragma once
// local_search.h — two-phase multi-neighbourhood local search.
//
// Phase 1 (hard-conflict repair) iterates over three neighbourhoods, applied
// in this order until one of them yields an accepted move:
//   N1  reassignment     — move one of the most conflicted genes to the
//                          non-tabu placement (day, period, room, parity) with
//                          the smallest overlap; accepted only if it strictly
//                          reduces the overlap of that gene.
//   N2  ejection chain   — move the most conflicted gene to a placement where
//                          it collides with exactly one other class j, eject j
//                          and relocate j to a conflict-free placement
//                          (chain of length two; strictly improving).
//   N3  swap             — exchange (day, period, room) of the most conflicted
//                          gene with another conflicted gene; accepted by the
//                          simulated-annealing rule exp(-Δ/T).
// Phase 2 (bounded window reduction) runs only on hard-feasible schedules and
// accepts only relocations with a strictly negative exact change of the
// weighted soft cost, so it never increases the objective.
#include "types.h"
#include "fitness.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <numeric>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>

struct LSParams {
    int    max_depth      = 50;    // max Phase-1 iterations
    int    max_win_depth  = 5;     // max Phase-2 attempts (genes examined)
    double sa_temp_init   = 10.0;  // initial temperature (reset at every call)
    double sa_cooling     = 0.92;  // multiplied once per Phase-1 iteration
    int    tabu_tenure    = 7;     // capacity of the FIFO tabu list
    int    ejection_tries = 10;    // max single-blocker placements tried in N2
};

// Counters accumulated over all LS calls of one run (for reporting).
struct LSStats {
    long calls = 0, improved_calls = 0;
    long phase1_iters = 0, n1_moves = 0, n2_moves = 0, n3_moves = 0;
    long phase2_moves = 0, phase2_runs = 0;
    double phase2_delta_sum = 0;   // Σ of the computed soft-cost changes of accepted Phase-2 moves
};

// FIFO tabu list with well-defined tenure: an assignment stays tabu while at
// least one copy of it is among the last `cap` recorded assignments.
class TabuList {
public:
    explicit TabuList(int cap) : cap_(cap) {}
    void add(uint64_t key) {
        if (cap_ <= 0) return;
        q_.push_back(key); ++cnt_[key];
        if ((int)q_.size() > cap_) {
            uint64_t old = q_.front(); q_.pop_front();
            auto it = cnt_.find(old);
            if (--it->second == 0) cnt_.erase(it);
        }
    }
    bool has(uint64_t key) const { return cnt_.count(key) > 0; }
private:
    int cap_;
    std::deque<uint64_t> q_;
    std::unordered_map<uint64_t, int> cnt_;
};

namespace ls_detail {

inline uint64_t key(const Problem& p, int i, int d, int s, int r, Freq f) {
    return ((((uint64_t)i * p.days + d) * p.slots + s) * p.A + r) * 3 + (uint64_t)f;
}

// Week patterns a gene may take: weekly requirements keep Weekly, fortnightly
// requirements may take either parity.
inline int parity_options(const Problem& p, int req, Freq out[2]) {
    if (!p.fortnightly(req)) { out[0] = Freq::Weekly; return 1; }
    out[0] = Freq::Numerator; out[1] = Freq::Denominator; return 2;
}

inline bool same_place(const Gene& a, int d, int s, int r, Freq f) {
    return a.day == d && a.slot == s && a.room == r && a.freq == f;
}

// Distinct genes (other than i) that would collide with requirement `req`
// placed at (d,s,r) with week mask m. Returns false as soon as more than
// `limit` distinct blockers are found.
inline bool blockers(const Schedule& sch, const Problem& p, const ScheduleIndex& idx,
                     int req, int d, int s, int r, int m, int limit,
                     std::vector<int>& out) {
    out.clear();
    const int t = idx.ts(d, s);
    auto scan = [&](const std::vector<int>& bucket) {
        for (int j : bucket) {
            if (!(week_mask(sch[j].freq) & m)) continue;
            if (std::find(out.begin(), out.end(), j) != out.end()) continue;
            out.push_back(j);
            if ((int)out.size() > limit) return false;
        }
        return true;
    };
    if (!scan(idx.lec_slot[idx.cell(p.req_lecturer[req], t)])) return false;
    for (int g : p.req_groups[req])
        if (!scan(idx.grp_slot[idx.cell(g, t)])) return false;
    if (!scan(idx.room_slot[idx.cell(r, t)])) return false;
    return true;
}

}  // namespace ls_detail

// Applies the two-phase LS to s in place; idx must have been built from s.
// On return idx is consistent with s and current_obj = f(s).
inline void memetic_local_search(Schedule& s, const Problem& p, ScheduleIndex& idx,
                                 std::mt19937& rng, const LSParams& ls,
                                 double& current_obj, LSStats* stats = nullptr) {
    using namespace ls_detail;
    const double obj_before = current_obj;
    double temp = ls.sa_temp_init;
    TabuList tabu(ls.tabu_tenure);
    std::uniform_real_distribution<> udist(0, 1);
    Freq opts[2];
    std::vector<int> blk;

    auto move_gene = [&](int i, int d, int sl, int r, Freq f) {
        idx.remove(i, s[i]);
        s[i].day = d; s[i].slot = sl; s[i].room = r; s[i].freq = f;
        idx.insert(i, s[i]);
    };
    auto record_tabu = [&](int i) {
        tabu.add(key(p, i, s[i].day, s[i].slot, s[i].room, s[i].freq));
    };

    // ── Phase 1: hard-conflict repair ───────────────────────────────────
    Schedule best_s = s;
    long best_tot = -1;
    std::vector<std::pair<int,int>> conflicted;
    std::vector<int> perm(p.V);
    std::iota(perm.begin(), perm.end(), 0);
    const int n_cand_max = std::max(1, (p.V + 9) / 10);   // ⌈V/10⌉

    auto collect_conflicted = [&]() {
        conflicted.clear();
        long tot = 0;
        std::shuffle(perm.begin(), perm.end(), rng);       // random tie-breaking
        for (int i : perm) {
            int ov = idx.overlap(s, i);
            if (ov > 0) { conflicted.push_back({ov, i}); tot += ov; }
        }
        std::stable_sort(conflicted.begin(), conflicted.end(),
                         [](const auto& a, const auto& b){ return a.first > b.first; });
        return tot;
    };

    long tot = collect_conflicted();
    best_tot = tot;
    for (int iter = 0; iter < ls.max_depth && tot > 0; ++iter) {
        if (stats) ++stats->phase1_iters;
        const int n_cand = std::min((int)conflicted.size(), n_cand_max);
        bool accepted = false;

        // N1: reassignment of one of the n_cand most conflicted genes.
        for (int ci = 0; ci < n_cand && !accepted; ++ci) {
            const int i = conflicted[ci].second;
            const int req = s[i].req;
            const Gene old = s[i];
            const int cur_ov = idx.overlap(s, i);
            idx.remove(i, old);
            int best_ov = cur_ov, bd = -1, bsl = -1, br = -1;
            Freq bf = old.freq;
            const int nopt = parity_options(p, req, opts);
            const int room0 = std::uniform_int_distribution<>(0, p.A - 1)(rng);
            for (int d = 0; d < p.days && best_ov > 0; ++d)
                for (int sl = 0; sl < p.slots && best_ov > 0; ++sl)
                    for (int o = 0; o < nopt && best_ov > 0; ++o) {
                        const int m = week_mask(opts[o]);
                        const int base = idx.base_overlap_at(req, d, sl, m);
                        if (base >= best_ov) continue;          // cannot improve
                        for (int rr = 0; rr < p.A; ++rr) {
                            const int r = (room0 + rr) % p.A;
                            if (same_place(old, d, sl, r, opts[o])) continue;
                            if (tabu.has(key(p, i, d, sl, r, opts[o]))) continue;
                            const int ov = base + idx.room_overlap_at(r, d, sl, m);
                            if (ov < best_ov) {
                                best_ov = ov; bd = d; bsl = sl; br = r; bf = opts[o];
                                if (best_ov == 0) break;
                            }
                        }
                    }
            idx.insert(i, old);
            if (bd >= 0) {
                record_tabu(i);
                move_gene(i, bd, bsl, br, bf);
                accepted = true;
                if (stats) ++stats->n1_moves;
            }
        }

        // N2: ejection chain of length two, started from the most conflicted
        // genes (at most three of them).
        for (int ci = 0; ci < std::min(n_cand, 3) && !accepted; ++ci) {
            const int i = conflicted[ci].second;
            const int req = s[i].req;
            const Gene old_i = s[i];
            idx.remove(i, old_i);
            std::vector<std::tuple<int,int,int,Freq,int>> cand;   // d, s, r, f, j
            const int nopt = parity_options(p, req, opts);
            for (int d = 0; d < p.days; ++d)
                for (int sl = 0; sl < p.slots; ++sl)
                    for (int o = 0; o < nopt; ++o)
                        for (int r = 0; r < p.A; ++r) {
                            if (same_place(old_i, d, sl, r, opts[o])) continue;
                            if (tabu.has(key(p, i, d, sl, r, opts[o]))) continue;
                            const int m = week_mask(opts[o]);
                            if (!blockers(s, p, idx, req, d, sl, r, m, 1, blk)) continue;
                            if (blk.size() == 1) cand.emplace_back(d, sl, r, opts[o], blk[0]);
                        }
            std::shuffle(cand.begin(), cand.end(), rng);
            const int tries = std::min((int)cand.size(), ls.ejection_tries);
            for (int k = 0; k < tries && !accepted; ++k) {
                auto [d, sl, r, f, j] = cand[k];
                s[i].day = d; s[i].slot = sl; s[i].room = r; s[i].freq = f;
                idx.insert(i, s[i]);
                const Gene old_j = s[j];
                idx.remove(j, old_j);
                // conflict-free placements for the ejected gene j
                std::vector<std::tuple<int,int,int,Freq>> dest;
                Freq jopts[2];
                const int jn = parity_options(p, old_j.req, jopts);
                for (int dd = 0; dd < p.days; ++dd)
                    for (int ss = 0; ss < p.slots; ++ss)
                        for (int o = 0; o < jn; ++o) {
                            const int m = week_mask(jopts[o]);
                            if (idx.base_overlap_at(old_j.req, dd, ss, m) > 0) continue;
                            for (int rr = 0; rr < p.A; ++rr) {
                                if (same_place(old_j, dd, ss, rr, jopts[o])) continue;
                                if (idx.room_overlap_at(rr, dd, ss, m) == 0)
                                    dest.emplace_back(dd, ss, rr, jopts[o]);
                            }
                        }
                if (!dest.empty()) {
                    auto [dd, ss, rr, ff] = dest[rng() % dest.size()];
                    tabu.add(key(p, i, old_i.day, old_i.slot, old_i.room, old_i.freq));
                    tabu.add(key(p, j, old_j.day, old_j.slot, old_j.room, old_j.freq));
                    s[j].day = dd; s[j].slot = ss; s[j].room = rr; s[j].freq = ff;
                    idx.insert(j, s[j]);
                    accepted = true;
                    if (stats) ++stats->n2_moves;
                } else {
                    idx.insert(j, old_j);          // undo the tentative chain
                    idx.remove(i, s[i]);
                    s[i] = old_i;
                }
            }
            if (!accepted) idx.insert(i, old_i);
        }

        // N3: swap with simulated-annealing acceptance.
        if (!accepted && n_cand >= 2) {
            const int i = conflicted[0].second;
            for (int ci2 = 1; ci2 < n_cand && !accepted; ++ci2) {
                const int j = conflicted[ci2].second;
                if (s[i].day == s[j].day && s[i].slot == s[j].slot && s[i].room == s[j].room)
                    continue;                                  // identical placement
                const Gene oi = s[i], oj = s[j];
                const int before = idx.overlap(s, i) + idx.overlap(s, j);
                idx.remove(i, oi); idx.remove(j, oj);
                std::swap(s[i].day, s[j].day);
                std::swap(s[i].slot, s[j].slot);
                std::swap(s[i].room, s[j].room);
                idx.insert(i, s[i]); idx.insert(j, s[j]);
                const int delta = idx.overlap(s, i) + idx.overlap(s, j) - before;
                if (delta <= 0 || udist(rng) < std::exp(-delta / temp)) {
                    tabu.add(key(p, i, oi.day, oi.slot, oi.room, oi.freq));
                    tabu.add(key(p, j, oj.day, oj.slot, oj.room, oj.freq));
                    accepted = true;
                    if (stats) ++stats->n3_moves;
                } else {
                    idx.remove(i, s[i]); idx.remove(j, s[j]);
                    s[i] = oi; s[j] = oj;
                    idx.insert(i, s[i]); idx.insert(j, s[j]);
                }
            }
        }

        temp *= ls.sa_cooling;                 // one cooling step per iteration
        if (!accepted) break;
        tot = collect_conflicted();
        if (tot < best_tot) { best_tot = tot; best_s = s; }
    }
    // Phase 1 returns the visited state with the smallest total overlap.
    if (tot > best_tot) { s = best_s; idx.build(s); tot = best_tot; }

    // ── Phase 2: bounded window reduction (hard-feasible schedules only) ─
    if (tot == 0 && ls.max_win_depth > 0) {
        if (stats) ++stats->phase2_runs;
        std::vector<char> tried(p.V, 0);
        std::vector<double> old_day(p.days), rem_day(p.days);
        for (int att = 0; att < ls.max_win_depth; ++att) {
            // gene with the largest soft local cost not yet examined
            int i = -1; double worst = 0;
            for (int k : perm) {
                if (tried[k]) continue;
                double c = local_soft_cost(s, k, p, idx);
                if (c > worst) { worst = c; i = k; }
            }
            if (i < 0) break;
            tried[i] = 1;
            const int req = s[i].req;
            const Gene old = s[i];
            for (int d = 0; d < p.days; ++d) old_day[d] = idx.soft_cost_day(req, d);
            idx.remove(i, old);
            for (int d = 0; d < p.days; ++d) rem_day[d] = idx.soft_cost_day(req, d);

            double best_delta = -1e-9;     // strictly negative improvement only
            int bd = -1, bsl = -1, br = -1; Freq bf = old.freq;
            const int nopt = parity_options(p, req, opts);
            for (int d = 0; d < p.days; ++d)
                for (int sl = 0; sl < p.slots; ++sl)
                    for (int o = 0; o < nopt; ++o) {
                        const int m = week_mask(opts[o]);
                        if (idx.base_overlap_at(req, d, sl, m) > 0) continue;
                        int room = -1;
                        if (idx.room_overlap_at(old.room, d, sl, m) == 0) room = old.room;
                        else for (int r = 0; r < p.A; ++r)
                            if (idx.room_overlap_at(r, d, sl, m) == 0) { room = r; break; }
                        if (room < 0) continue;
                        if (same_place(old, d, sl, room, opts[o])) continue;
                        Gene g = old; g.day = d; g.slot = sl; g.room = room; g.freq = opts[o];
                        idx.insert(i, g);
                        const double new_d = idx.soft_cost_day(req, d);
                        idx.remove(i, g);
                        double delta;
                        if (d == old.day) delta = new_d - old_day[d];
                        else delta = (rem_day[old.day] + new_d) - (old_day[old.day] + old_day[d]);
                        if (delta < best_delta) {
                            best_delta = delta; bd = d; bsl = sl; br = room; bf = opts[o];
                        }
                    }
            if (bd >= 0) {
                s[i].day = bd; s[i].slot = bsl; s[i].room = br; s[i].freq = bf;
                idx.insert(i, s[i]);
                if (stats) { ++stats->phase2_moves; stats->phase2_delta_sum += best_delta; }
            } else {
                idx.insert(i, old);
            }
        }
    }

    current_obj = objective(s, p, idx);
    if (stats) {
        ++stats->calls;
        if (current_obj < obj_before) ++stats->improved_calls;
    }
}
