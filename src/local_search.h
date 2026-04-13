#pragma once
#include "types.h"
#include "fitness.h"
#include <random>
#include <algorithm>
#include <vector>
#include <numeric>
#include <unordered_set>
#include <cmath>

struct LSParams {
    int    max_depth     = 50;    // max LS iterations for overlap repair
    int    max_win_depth = 5;     // max LS iterations for window reduction
    double sa_temp_init  = 10.0;
    double sa_cooling    = 0.92;
    int    tabu_tenure   = 7;
};

struct TabuEntry { int gene, day, slot, room; };

static inline uint64_t tabu_hash(int gene, int d, int s, int r) {
    return ((uint64_t)gene << 24) | ((uint64_t)d << 16) | ((uint64_t)s << 8) | (uint64_t)r;
}

void memetic_local_search(Schedule& s, const Problem& p, ScheduleIndex& idx,
                          std::mt19937& rng, const LSParams& ls,
                          double& current_obj) {
    double temp = ls.sa_temp_init;
    std::unordered_set<uint64_t> tabu;
    std::vector<TabuEntry> tabu_queue;
    std::uniform_real_distribution<> udist(0, 1);

    auto add_tabu = [&](int i, int d, int sl, int r) {
        tabu.insert(tabu_hash(i, d, sl, r));
        tabu_queue.push_back({i, d, sl, r});
        if ((int)tabu_queue.size() > ls.tabu_tenure) {
            auto& old = tabu_queue.front();
            tabu.erase(tabu_hash(old.gene, old.day, old.slot, old.room));
            tabu_queue.erase(tabu_queue.begin());
        }
    };
    auto is_tabu = [&](int i, int d, int sl, int r) {
        return tabu.count(tabu_hash(i, d, sl, r)) > 0;
    };

    // Helper: compute overlap for gene i at placement (d,sl,r)
    // accounting for self-removal if gene i is currently at (d,sl)

    // ── Phase 1: Overlap repair (hard constraints) ──────────────────────
    for (int iter = 0; iter < ls.max_depth; ++iter) {
        std::vector<std::pair<int,int>> conflicted;
        for (int i = 0; i < p.V; ++i) {
            int ov = idx.overlap(s, i);
            if (ov > 0) conflicted.push_back({ov, i});
        }
        if (conflicted.empty()) break;

        std::sort(conflicted.begin(), conflicted.end(), std::greater<>());
        int n_cand = std::min((int)conflicted.size(), std::max(1, p.V / 10));
        bool improved = false;

        // N1: Single-gene reassignment — index-guided search
        // First find timeslots where lecturer is free, then check groups+rooms
        for (int ci = 0; ci < n_cand && !improved; ++ci) {
            int i = conflicted[ci].second;
            int l = p.req_lecturer[s[i].req];
            const auto& groups = p.req_groups[s[i].req];
            int cur_ov = idx.overlap(s, i);
            int best_ov = cur_ov;
            int bd = s[i].day, bsl = s[i].slot, br = s[i].room;

            for (int d = 0; d < p.days; ++d)
                for (int sl = 0; sl < p.slots; ++sl) {
                    int ts = d * p.slots + sl;
                    // Quick filter: skip if lecturer has conflicts here
                    int lec_cnt = (int)idx.lec_slot[l][ts].size();
                    if (d == s[i].day && sl == s[i].slot) --lec_cnt;
                    if (lec_cnt > 0 && best_ov == 0) continue;

                    // Check group conflicts at this timeslot
                    int grp_ov = 0;
                    for (int g : groups) {
                        int gc = (int)idx.grp_slot[g][ts].size();
                        if (d == s[i].day && sl == s[i].slot) --gc;
                        grp_ov += gc;
                    }
                    int base_ov = lec_cnt + grp_ov;
                    if (base_ov >= best_ov && best_ov == 0) continue;

                    // Only scan rooms if timeslot is promising
                    for (int r = 0; r < p.A; ++r) {
                        if (is_tabu(i, d, sl, r)) continue;
                        int rc = (int)idx.room_slot[r][ts].size();
                        if (d == s[i].day && sl == s[i].slot && r == s[i].room) --rc;
                        int ov = base_ov + rc;
                        if (ov < best_ov) {
                            best_ov = ov; bd = d; bsl = sl; br = r;
                            if (best_ov == 0) goto n1_found;
                        }
                    }
                }
            n1_found:
            if (bd != s[i].day || bsl != s[i].slot || br != s[i].room) {
                double delta = best_ov - cur_ov;
                if (delta < 0 || udist(rng) < std::exp(-delta / temp)) {
                    add_tabu(i, s[i].day, s[i].slot, s[i].room);
                    idx.remove(i, s[i], l, groups);
                    s[i].day = bd; s[i].slot = bsl; s[i].room = br;
                    idx.insert(i, s[i], l, groups);
                    improved = true;
                }
            }
        }

        // N2: Swap two conflicted genes
        if (!improved && n_cand >= 2) {
            int i = conflicted[0].second;
            for (int ci2 = 1; ci2 < n_cand && !improved; ++ci2) {
                int j = conflicted[ci2].second;
                if (i == j) continue;
                int l_i = p.req_lecturer[s[i].req], l_j = p.req_lecturer[s[j].req];
                const auto& g_i = p.req_groups[s[i].req];
                const auto& g_j = p.req_groups[s[j].req];
                int ov_before = idx.overlap(s, i) + idx.overlap(s, j);

                idx.remove(i, s[i], l_i, g_i);
                idx.remove(j, s[j], l_j, g_j);
                std::swap(s[i].day, s[j].day);
                std::swap(s[i].slot, s[j].slot);
                std::swap(s[i].room, s[j].room);
                idx.insert(i, s[i], l_i, g_i);
                idx.insert(j, s[j], l_j, g_j);

                int ov_after = idx.overlap(s, i) + idx.overlap(s, j);
                if (ov_after < ov_before ||
                    udist(rng) < std::exp(-(ov_after - ov_before) / temp)) {
                    improved = true;
                } else {
                    idx.remove(i, s[i], l_i, g_i);
                    idx.remove(j, s[j], l_j, g_j);
                    std::swap(s[i].day, s[j].day);
                    std::swap(s[i].slot, s[j].slot);
                    std::swap(s[i].room, s[j].room);
                    idx.insert(i, s[i], l_i, g_i);
                    idx.insert(j, s[j], l_j, g_j);
                }
            }
        }

        // N3: Chain move to random zero-overlap slot
        if (!improved && n_cand >= 1) {
            int i = conflicted[0].second;
            int l = p.req_lecturer[s[i].req];
            const auto& groups = p.req_groups[s[i].req];
            std::vector<std::tuple<int,int,int>> candidates;
            for (int d = 0; d < p.days; ++d)
                for (int sl = 0; sl < p.slots; ++sl) {
                    int ts = d * p.slots + sl;
                    if (!idx.lec_slot[l][ts].empty()) {
                        // Check if it's only self
                        if (!(d == s[i].day && sl == s[i].slot &&
                              (int)idx.lec_slot[l][ts].size() == 1)) continue;
                    }
                    bool grp_ok = true;
                    for (int g : groups) {
                        int gc = (int)idx.grp_slot[g][ts].size();
                        if (d == s[i].day && sl == s[i].slot) --gc;
                        if (gc > 0) { grp_ok = false; break; }
                    }
                    if (!grp_ok) continue;
                    for (int r = 0; r < p.A; ++r) {
                        int rc = (int)idx.room_slot[r][ts].size();
                        if (d == s[i].day && sl == s[i].slot && r == s[i].room) --rc;
                        if (rc == 0) candidates.emplace_back(d, sl, r);
                    }
                }
            if (!candidates.empty()) {
                auto [nd, nsl, nr] = candidates[rng() % candidates.size()];
                add_tabu(i, s[i].day, s[i].slot, s[i].room);
                idx.remove(i, s[i], l, groups);
                s[i].day = nd; s[i].slot = nsl; s[i].room = nr;
                idx.insert(i, s[i], l, groups);
                improved = true;
            }
        }

        temp *= ls.sa_cooling;
        if (!improved) break;
    }

    // ── Phase 2: Limited window reduction (soft constraints) ────────────
    // Only runs if hard constraints are fully satisfied.
    // Limited to max_win_depth moves. Checks ALL constraints.
    {
        bool any_hard = false;
        for (int i = 0; i < p.V && !any_hard; ++i)
            if (idx.overlap(s, i) > 0) any_hard = true;

        if (!any_hard) {
            for (int witer = 0; witer < ls.max_win_depth; ++witer) {
                // Find gene with highest window contribution
                int best_gene = -1;
                double best_win_cost = 0;
                for (int i = 0; i < p.V; ++i) {
                    int l = p.req_lecturer[s[i].req];
                    double w = ScheduleIndex::windows(idx.lec_day[l][s[i].day]);
                    for (int g : p.req_groups[s[i].req])
                        w += ScheduleIndex::windows(idx.grp_day[g][s[i].day]);
                    if (w > best_win_cost) { best_win_cost = w; best_gene = i; }
                }
                if (best_gene < 0 || best_win_cost == 0) break;

                int i = best_gene;
                int l = p.req_lecturer[s[i].req];
                const auto& groups = p.req_groups[s[i].req];
                double cur_win = best_win_cost;
                double best_new_win = cur_win;
                int bd = s[i].day, bsl = s[i].slot, br = s[i].room;

                idx.remove(i, s[i], l, groups);
                for (int d = 0; d < p.days; ++d)
                    for (int sl = 0; sl < p.slots; ++sl) {
                        int ts = d * p.slots + sl;
                        if (!idx.lec_slot[l][ts].empty()) continue;
                        bool grp_ok = true;
                        for (int g : groups)
                            if (!idx.grp_slot[g][ts].empty()) { grp_ok = false; break; }
                        if (!grp_ok) continue;

                        // Compute window cost
                        auto& ld = idx.lec_day[l][d];
                        ld.insert(std::upper_bound(ld.begin(), ld.end(), sl), sl);
                        double w = ScheduleIndex::windows(ld);
                        ld.erase(std::find(ld.begin(), ld.end(), sl));
                        for (int g : groups) {
                            auto& gd = idx.grp_day[g][d];
                            gd.insert(std::upper_bound(gd.begin(), gd.end(), sl), sl);
                            w += ScheduleIndex::windows(gd);
                            gd.erase(std::find(gd.begin(), gd.end(), sl));
                        }

                        if (w < best_new_win) {
                            for (int r = 0; r < p.A; ++r) {
                                if (idx.room_slot[r][ts].empty()) {
                                    best_new_win = w; bd = d; bsl = sl; br = r;
                                    if (w == 0) goto win_found;
                                    break;
                                }
                            }
                        }
                    }
                win_found:

                if (best_new_win < cur_win) {
                    s[i].day = bd; s[i].slot = bsl; s[i].room = br;
                    idx.insert(i, s[i], l, groups);
                } else {
                    idx.insert(i, s[i], l, groups);
                    break;
                }
            }
        }
    }

    current_obj = objective(s, p, idx);
}
