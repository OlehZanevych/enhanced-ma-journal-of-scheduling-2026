#pragma once
// ma.h — genetic / memetic algorithm main loop.
#include "types.h"
#include "fitness.h"
#include "local_search.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct MAParams {
    int    pop_size      = 20;     // N_pop
    double cross_frac    = 0.5;    // crossover offspring = floor(cross_frac * N_pop)
    double CR_min        = 0.05;   // replaced-gene fraction range in crossover
    double CR_max        = 0.20;
    double mut_gene_frac = 0.10;   // m_gene: fraction of genes considered in a mutant
    double MR_day        = 0.25;
    double MR_slot       = 0.25;
    double MR_room       = 0.25;
    double MR_parity     = 0.25;
    int    elites        = 2;
    int    tournament    = 3;
    int    stagnation    = 30;     // restart after this many non-improving generations
    double restart_frac  = 0.5;
    int    max_iter      = 5000;

    // Local-search application fraction p_LS (fraction of the mutants that
    // receive LS in a generation).
    bool   adaptive      = false;
    double ls_prob_init  = 0.0;    // initial value and value after a restart
    double ls_prob_min   = 0.15;
    double ls_prob_max   = 1.0;
    double ls_inc        = 0.06;   // after a strict improvement of the best-so-far
    double ls_dec        = 0.01;   // after a non-improving generation
    LSParams ls;
};

// Throws std::invalid_argument if a parameter is outside its valid range.
inline void validate_params(const MAParams& m, const Problem& p) {
    auto req = [](bool ok, const char* what) { if (!ok) throw std::invalid_argument(what); };
    req(p.V >= 2, "V must be at least 2");
    req(m.pop_size >= 3, "pop_size must be at least 3 (three distinct crossover parents)");
    req(m.cross_frac > 0 && m.cross_frac <= 1, "cross_frac must be in (0, 1]");
    req(m.CR_min > 0 && m.CR_min <= m.CR_max && m.CR_max < 1, "need 0 < CR_min <= CR_max < 1");
    req(m.mut_gene_frac > 0 && m.mut_gene_frac <= 1, "mut_gene_frac must be in (0, 1]");
    for (double r : {m.MR_day, m.MR_slot, m.MR_room, m.MR_parity})
        req(r >= 0 && r <= 1, "mutation rates must be in [0, 1]");
    req(m.elites >= 0 && m.elites <= m.pop_size, "elites must be in [0, pop_size]");
    req(m.tournament >= 1, "tournament size must be positive");
    req(m.stagnation > 0, "stagnation limit must be positive");
    req(m.restart_frac >= 0 && m.restart_frac <= 1, "restart_frac must be in [0, 1]");
    req(m.max_iter > 0, "max_iter must be positive");
    req(m.ls_prob_init >= 0 && m.ls_prob_init <= 1, "ls_prob_init must be in [0, 1]");
    req(!m.adaptive || (0 <= m.ls_prob_min && m.ls_prob_min <= m.ls_prob_init &&
                        m.ls_prob_init <= m.ls_prob_max && m.ls_prob_max <= 1),
        "adaptive bounds must satisfy 0 <= p_min <= p_init <= p_max <= 1");
    req(m.ls_inc >= 0 && m.ls_dec >= 0, "adaptation steps must be non-negative");
    req(m.ls.max_depth >= 0 && m.ls.max_win_depth >= 0 && m.ls.tabu_tenure >= 0 &&
        m.ls.ejection_tries >= 0, "LS depths, tenure and ejection tries must be non-negative");
    req(m.ls.sa_temp_init > 0 && m.ls.sa_cooling > 0 && m.ls.sa_cooling <= 1,
        "need T0 > 0 and 0 < cooling <= 1");
}

// ── Helpers ─────────────────────────────────────────────────────────────────
inline Gene random_gene(int req, const Problem& p, std::mt19937& rng) {
    Gene g;
    g.req  = req;
    g.day  = std::uniform_int_distribution<>(0, p.days  - 1)(rng);
    g.slot = std::uniform_int_distribution<>(0, p.slots - 1)(rng);
    g.room = std::uniform_int_distribution<>(0, p.A     - 1)(rng);
    g.freq = p.req_freq[req];          // weekly, or the initial parity from input
    return g;
}

inline Schedule random_schedule(const Problem& p, std::mt19937& rng) {
    Schedule s(p.V);
    for (int i = 0; i < p.V; ++i) s[i] = random_gene(i, p, rng);
    return s;
}

// Fraction of genes that differ in day, period, room or parity.
inline double schedule_distance(const Schedule& a, const Schedule& b) {
    int diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].day != b[i].day || a[i].slot != b[i].slot ||
            a[i].room != b[i].room || a[i].freq != b[i].freq) ++diff;
    return (double)diff / a.size();
}

// k gene indices with the largest local surrogate (ties broken randomly).
inline std::vector<int> worst_genes(const Schedule& s, int k, const Problem& p,
                                    const ScheduleIndex& idx, std::mt19937& rng) {
    std::vector<double> lof(s.size());
    for (int i = 0; i < (int)s.size(); ++i) lof[i] = local_objective(s, i, p, idx);
    std::vector<int> order(s.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b){ return lof[a] > lof[b]; });
    order.resize(k);
    return order;
}

// ── Three-parent crossover ──────────────────────────────────────────────────
inline Schedule crossover(const Schedule& s1, const Schedule& s2, const Schedule& s3,
                          int k, const Problem& p, std::mt19937& rng,
                          ScheduleIndex& idx1, ScheduleIndex& idx2, ScheduleIndex& idx3) {
    Schedule child = s1;
    for (int i : worst_genes(s1, k, p, idx1, rng)) {
        double l2 = local_objective(s2, i, p, idx2);
        double l3 = local_objective(s3, i, p, idx3);
        child[i] = (l2 <= l3) ? s2[i] : s3[i];
    }
    return child;
}

// ── Adaptive mutation ───────────────────────────────────────────────────────
inline Schedule mutate(const Schedule& s, const Problem& p, std::mt19937& rng,
                       const MAParams& prm, double mr_scale, ScheduleIndex& idx) {
    Schedule child = s;
    const int k = std::max(1, (int)(prm.mut_gene_frac * p.V));
    std::uniform_real_distribution<> u(0, 1);
    auto flip = [&](double base) { return u(rng) < base * mr_scale; };
    for (int i : worst_genes(s, k, p, idx, rng)) {
        Gene& g = child[i];
        if (flip(prm.MR_day))  g.day  = std::uniform_int_distribution<>(0, p.days  - 1)(rng);
        if (flip(prm.MR_slot)) g.slot = std::uniform_int_distribution<>(0, p.slots - 1)(rng);
        if (flip(prm.MR_room)) g.room = std::uniform_int_distribution<>(0, p.A     - 1)(rng);
        if (flip(prm.MR_parity) && p.fortnightly(g.req))
            g.freq = (g.freq == Freq::Numerator) ? Freq::Denominator : Freq::Numerator;
    }
    return child;
}

// ── Survivor selection: elitism + tournament over the pool ─────────────────
inline void select_survivors(const std::vector<Schedule>& pool, const std::vector<double>& sc,
                             int n, int elites, int tournament, std::mt19937& rng,
                             std::vector<Schedule>& out, std::vector<double>& out_sc) {
    std::vector<int> order(pool.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b){ return sc[a] < sc[b]; });
    out.clear(); out_sc.clear();
    for (int i = 0; i < elites && i < (int)pool.size(); ++i) {
        out.push_back(pool[order[i]]); out_sc.push_back(sc[order[i]]);
    }
    std::uniform_int_distribution<> pick(0, (int)pool.size() - 1);
    while ((int)out.size() < n) {
        int best = pick(rng);
        for (int t = 1; t < tournament; ++t) {
            int c = pick(rng);
            if (sc[c] < sc[best]) best = c;
        }
        out.push_back(pool[best]); out_sc.push_back(sc[best]);
    }
}

// ── Iteration record ────────────────────────────────────────────────────────
struct IterRecord {
    int    iteration;
    double best_score;       // best-so-far objective after this generation
    double iter_score;       // best objective in this generation's pool
    double iter_time_sec;
    double cumul_time_sec;
    bool   restart;
    bool   improved;         // best-so-far strictly improved by this generation's pool
    int    stagnation;       // stagnation counter after the update, BEFORE a restart reset
    double ls_prob_used;     // p_LS used in this generation
    int    n_ls;             // number of LS applications in this generation
    double ls_prob_next;     // p_LS after adaptation/restart (used next)
    double avg_diversity;    // mean pairwise distance over the whole population
    long   best_conflicts;   // conflicting pairs of the best-so-far schedule
};

struct MAResult {
    Schedule   best;
    double     best_score;
    double     initial_best;     // best objective of the initial population
    int        iterations;
    double     elapsed_sec;
    std::vector<IterRecord> records;
    LSStats    ls_stats;
};

// ── Restart: replace the n worst members by random schedules ───────────────
// Each new schedule is evaluated and compared with the best-so-far archive.
template <class Eval>
inline void restart_worst(std::vector<Schedule>& pop, std::vector<double>& scores, int n,
                          const Problem& p, std::mt19937& rng, Eval eval,
                          Schedule& best, double& best_score) {
    std::vector<int> ord(pop.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b){ return scores[a] > scores[b]; });
    for (int k = 0; k < n && k < (int)pop.size(); ++k) {
        pop[ord[k]] = random_schedule(p, rng);
        scores[ord[k]] = eval(pop[ord[k]]);
        if (scores[ord[k]] < best_score) { best_score = scores[ord[k]]; best = pop[ord[k]]; }
    }
}

// ── Main loop ───────────────────────────────────────────────────────────────
inline MAResult run_ma(const Problem& p, const MAParams& prm,
                       std::mt19937& rng, bool verbose = false) {
    using clk = std::chrono::steady_clock;
    validate_params(prm, p);
    const auto t_start = clk::now();
    auto elapsed = [&]{ return std::chrono::duration<double>(clk::now() - t_start).count(); };

    ScheduleIndex idx(p), idx2(p), idx3(p);
    auto eval = [&](const Schedule& s) { return objective(s, p, idx); };
    LSStats ls_stats;

    // Initial population
    std::vector<Schedule> pop(prm.pop_size);
    std::vector<double>   scores(prm.pop_size);
    for (int k = 0; k < prm.pop_size; ++k) {
        pop[k] = random_schedule(p, rng);
        scores[k] = eval(pop[k]);
    }
    int bi = (int)(std::min_element(scores.begin(), scores.end()) - scores.begin());
    double   best_score = scores[bi];
    Schedule best       = pop[bi];
    const double initial_best = best_score;

    std::vector<IterRecord> records;
    int    stagnation_cnt = 0;
    double ls_prob = prm.ls_prob_init;
    std::uniform_int_distribution<> pop_pick(0, prm.pop_size - 1);
    const int k_min = std::max(1, (int)std::ceil(prm.CR_min * p.V));
    const int k_max = std::max(k_min, std::min(p.V - 1, (int)std::floor(prm.CR_max * p.V)));
    std::uniform_int_distribution<> k_dist(k_min, k_max);

    std::vector<Schedule> pool, next_pop;
    std::vector<double>   pool_sc, next_sc;

    for (int iter = 1; iter <= prm.max_iter; ++iter) {
        if (best_score == 0.0) break;                 // f = 0 is a proven optimum
        const auto t_iter = clk::now();
        const double p_used = ls_prob;
        const double mr_scale = 1.0 + (double)stagnation_cnt / prm.stagnation;
        const int n_cross = std::max(1, (int)(prm.cross_frac * prm.pop_size));

        pool.clear(); pool_sc.clear();
        for (int k = 0; k < prm.pop_size; ++k) { pool.push_back(pop[k]); pool_sc.push_back(scores[k]); }

        // Crossover offspring: three distinct parents drawn uniformly.
        for (int c = 0; c < n_cross; ++c) {
            int i1 = pop_pick(rng), i2, i3;
            do { i2 = pop_pick(rng); } while (i2 == i1);
            do { i3 = pop_pick(rng); } while (i3 == i1 || i3 == i2);
            const int k = k_dist(rng);
            idx.build(pop[i1]); idx2.build(pop[i2]); idx3.build(pop[i3]);
            Schedule child = crossover(pop[i1], pop[i2], pop[i3], k, p, rng, idx, idx2, idx3);
            pool_sc.push_back(eval(child));
            pool.push_back(std::move(child));
        }

        // Mutant offspring: exactly one mutant per parent (|M_t| = N_pop).
        std::vector<Schedule> mutants;
        std::vector<double>   mut_sc;
        mutants.reserve(prm.pop_size);
        for (const auto& s : pop) {
            idx.build(s);
            mutants.push_back(mutate(s, p, rng, prm, mr_scale, idx));
            mut_sc.push_back(eval(mutants.back()));
        }

        // Selective LS: the n_LS highest-penalty mutants (pre-LS objective).
        int n_ls = 0;
        if (p_used > 0) {
            n_ls = std::max(1, (int)std::floor(p_used * mutants.size() + 1e-9));
            n_ls = std::min(n_ls, (int)mutants.size());
            std::vector<int> order(mutants.size());
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            std::stable_sort(order.begin(), order.end(),
                             [&](int a, int b){ return mut_sc[a] > mut_sc[b]; });
            for (int k = 0; k < n_ls; ++k) {
                const int i = order[k];
                idx.build(mutants[i]);
                memetic_local_search(mutants[i], p, idx, rng, prm.ls, mut_sc[i], &ls_stats);
            }
        }
        for (size_t k = 0; k < mutants.size(); ++k) {
            pool.push_back(std::move(mutants[k])); pool_sc.push_back(mut_sc[k]);
        }

        // Best-so-far archive
        bool improved = false;
        int  pool_best = 0;
        for (int k = 0; k < (int)pool.size(); ++k) {
            if (pool_sc[k] < pool_sc[pool_best]) pool_best = k;
            if (pool_sc[k] < best_score) { best_score = pool_sc[k]; best = pool[k]; improved = true; }
        }
        const double iter_best = pool_sc[pool_best];

        select_survivors(pool, pool_sc, prm.pop_size, prm.elites, prm.tournament, rng,
                         next_pop, next_sc);
        pop.swap(next_pop); scores.swap(next_sc);

        stagnation_cnt = improved ? 0 : stagnation_cnt + 1;
        const int stagnation_logged = stagnation_cnt;
        if (prm.adaptive)
            ls_prob = improved ? std::min(prm.ls_prob_max, ls_prob + prm.ls_inc)
                               : std::max(prm.ls_prob_min, ls_prob - prm.ls_dec);

        // Restart: replace the worst half by random schedules.
        bool did_restart = false;
        if (stagnation_cnt >= prm.stagnation) {
            restart_worst(pop, scores, (int)(prm.restart_frac * prm.pop_size), p, rng, eval,
                          best, best_score);
            stagnation_cnt = 0;
            ls_prob = prm.ls_prob_init;
            did_restart = true;
        }

        // Diversity over all population pairs (parity included).
        double avg_div = 0; int n_pairs = 0;
        for (int a = 0; a < prm.pop_size; ++a)
            for (int b = a + 1; b < prm.pop_size; ++b) { avg_div += schedule_distance(pop[a], pop[b]); ++n_pairs; }
        if (n_pairs) avg_div /= n_pairs;

        const long best_conf = evaluate(best, p, idx).conflict_pairs;
        const double iter_sec = std::chrono::duration<double>(clk::now() - t_iter).count();
        records.push_back({iter, best_score, iter_best, iter_sec, elapsed(), did_restart,
                           improved, stagnation_logged, p_used, n_ls, ls_prob, avg_div, best_conf});
        if (verbose) {
            printf("  iter %5d | best=%10.2f | iter_best=%10.2f | ls_p=%.2f n_ls=%2d | div=%.3f%s\n",
                   iter, best_score, iter_best, p_used, n_ls, avg_div, did_restart ? " [RESTART]" : "");
            fflush(stdout);
        }
    }
    return {best, best_score, initial_best, (int)records.size(), elapsed(), records, ls_stats};
}
