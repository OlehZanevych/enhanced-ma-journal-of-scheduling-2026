#pragma once
#include "types.h"
#include "fitness.h"
#include "local_search.h"
#include <random>
#include <algorithm>
#include <vector>
#include <numeric>
#include <chrono>

struct MAParams {
    int    S            = 20;     // population size
    double C            = 0.5;    // crossover fraction
    double CR_min       = 0.05;
    double CR_max       = 0.20;
    double M            = 0.10;   // mutation gene fraction
    double MR_day       = 0.25;
    double MR_slot      = 0.25;
    double MR_room      = 0.25;
    double MR_freq      = 0.25;
    int    elites       = 2;
    int    tournament   = 3;
    int    stagnation   = 30;
    double restart_frac = 0.5;
    int    max_iter     = 500;

    // Memetic-specific parameters
    double ls_prob_init = 0.3;    // initial LS application probability
    double ls_prob_max  = 1.0;    // max LS probability (during stagnation)
    double ls_adapt_rate= 0.02;   // LS probability adjustment step
    int    ls_max_per_iter = 5;   // max LS applications per iteration
    double div_threshold= 0.15;
    LSParams ls;
};

// ── Helpers ─────────────────────────────────────────────────────────────────

inline Gene random_gene(int req, const Problem& p, std::mt19937& rng) {
    Gene g;
    g.req  = req;
    g.day  = std::uniform_int_distribution<>(0, p.days  - 1)(rng);
    g.slot = std::uniform_int_distribution<>(0, p.slots - 1)(rng);
    g.room = std::uniform_int_distribution<>(0, p.A     - 1)(rng);
    g.freq = p.req_freq[req];
    return g;
}

inline Schedule random_schedule(const Problem& p, std::mt19937& rng) {
    Schedule s(p.V);
    for (int i = 0; i < p.V; ++i) s[i] = random_gene(i, p, rng);
    return s;
}

// Hamming distance between two schedules (fraction of differing genes)
inline double schedule_distance(const Schedule& a, const Schedule& b) {
    int diff = 0;
    for (int i = 0; i < (int)a.size(); ++i)
        if (a[i].day != b[i].day || a[i].slot != b[i].slot || a[i].room != b[i].room)
            ++diff;
    return (double)diff / a.size();
}

// Top-k gene indices by local objective descending
inline std::vector<int> worst_genes(const Schedule& s, int k,
                                    const Problem& p, const ScheduleIndex& idx) {
    std::vector<double> lof(s.size());
    for (int i = 0; i < (int)s.size(); ++i)
        lof[i] = local_objective(s, i, p, idx);
    std::vector<int> order(s.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b){ return lof[a] > lof[b]; });
    order.resize(k);
    return order;
}

// ── Three-parent crossover ──────────────────────────────────────────────────
Schedule crossover(const Schedule& s1, const Schedule& s2, const Schedule& s3,
                   int r, const Problem& p,
                   ScheduleIndex& idx1, ScheduleIndex& idx2, ScheduleIndex& idx3) {
    Schedule child = s1;
    auto bad = worst_genes(s1, r, p, idx1);
    for (int i : bad) {
        double l2 = local_objective(s2, i, p, idx2);
        double l3 = local_objective(s3, i, p, idx3);
        child[i] = (l2 <= l3) ? s2[i] : s3[i];
    }
    return child;
}

// ── Adaptive mutation ───────────────────────────────────────────────────────
Schedule mutate(const Schedule& s, const Problem& p, std::mt19937& rng,
                const MAParams& params, double mr_scale, ScheduleIndex& idx) {
    Schedule child = s;
    int k = std::max(1, (int)(params.M * p.V));
    auto bad = worst_genes(s, k, p, idx);

    auto flip = [&](double base) {
        return std::uniform_real_distribution<>(0,1)(rng) < base * mr_scale;
    };
    for (int i : bad) {
        Gene& g = child[i];
        if (flip(params.MR_day))  g.day  = std::uniform_int_distribution<>(0, p.days  - 1)(rng);
        if (flip(params.MR_slot)) g.slot = std::uniform_int_distribution<>(0, p.slots - 1)(rng);
        if (flip(params.MR_room)) g.room = std::uniform_int_distribution<>(0, p.A     - 1)(rng);
        if (flip(params.MR_freq) && p.req_freq[g.req] != Freq::Weekly)
            g.freq = (g.freq == Freq::Numerator) ? Freq::Denominator : Freq::Numerator;
    }
    return child;
}

// ── Tournament selection ────────────────────────────────────────────────────
std::vector<Schedule> select(std::vector<Schedule>& pool,
                              const std::vector<double>& scores,
                              int S, int elites, int tournament,
                              std::mt19937& rng) {
    std::vector<int> order(pool.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b){ return scores[a] < scores[b]; });

    std::vector<Schedule> next;
    next.reserve(S);
    for (int i = 0; i < elites && i < (int)pool.size(); ++i)
        next.push_back(pool[order[i]]);

    std::uniform_int_distribution<> pick(0, (int)pool.size() - 1);
    while ((int)next.size() < S) {
        int best = pick(rng);
        for (int t = 1; t < tournament; ++t) {
            int c = pick(rng);
            if (scores[c] < scores[best]) best = c;
        }
        next.push_back(pool[best]);
    }
    return next;
}

// ── Distance-based replacement ──────────────────────────────────────────────
// Replace the most similar individual in population if offspring is better
void diversity_replacement(std::vector<Schedule>& pop, std::vector<double>& scores,
                           Schedule& offspring, double off_score) {
    int most_similar = -1;
    double min_dist = 1e18;
    for (int i = 0; i < (int)pop.size(); ++i) {
        double d = schedule_distance(pop[i], offspring);
        if (d < min_dist) { min_dist = d; most_similar = i; }
    }
    if (most_similar >= 0 && off_score < scores[most_similar]) {
        pop[most_similar] = std::move(offspring);
        scores[most_similar] = off_score;
    }
}

// ── Iteration record ────────────────────────────────────────────────────────
struct IterRecord {
    int    iteration;
    double best_score;
    double iter_score;
    double iter_time_sec;
    double cumul_time_sec;
    bool   restart;
    double ls_prob;          // current LS application probability
    double avg_diversity;    // average pairwise distance in population
};

struct MAResult {
    Schedule best;
    double   best_score;
    int      iterations;
    double   elapsed_sec;
    std::vector<IterRecord> records;
};

// ── Main MA loop ────────────────────────────────────────────────────────────
MAResult run_ma(const Problem& p, const MAParams& params,
                std::mt19937& rng, bool verbose = true) {
    using clk = std::chrono::steady_clock;
    ScheduleIndex idx(p), idx2(p), idx3(p);

    auto eval_one = [&](const Schedule& s) -> double {
        idx.build(s); return objective(s, p, idx);
    };
    auto eval_all = [&](const std::vector<Schedule>& v) {
        std::vector<double> sc(v.size());
        for (int i = 0; i < (int)v.size(); ++i) sc[i] = eval_one(v[i]);
        return sc;
    };

    // Initialise population
    std::vector<Schedule> pop(params.S);
    for (auto& s : pop) s = random_schedule(p, rng);
    std::vector<double> scores = eval_all(pop);

    int bi = (int)(std::min_element(scores.begin(), scores.end()) - scores.begin());
    double best_score = scores[bi];
    Schedule best = pop[bi];

    std::vector<IterRecord> records;
    int stagnation_cnt = 0;
    double ls_prob = params.ls_prob_init;
    std::uniform_int_distribution<> pop_pick(0, params.S - 1);
    std::uniform_real_distribution<> rdist(0, 1);

    auto t_start = clk::now();
    auto elapsed = [&]{ return std::chrono::duration<double>(clk::now() - t_start).count(); };

    for (int iter = 1; iter <= params.max_iter; ++iter) {
        if (best_score == 0.0) break;
        auto t_iter = clk::now();

        double mr_scale = 1.0 + (double)stagnation_cnt / params.stagnation;
        int n_cross = std::max(1, (int)(params.C * params.S));

        std::vector<Schedule> offspring;
        offspring.reserve(n_cross + params.S);

        // Crossover offspring
        for (int c = 0; c < n_cross; ++c) {
            int i1 = pop_pick(rng), i2, i3;
            do { i2 = pop_pick(rng); } while (i2 == i1);
            do { i3 = pop_pick(rng); } while (i3 == i1 || i3 == i2);
            int r = (int)(params.CR_min * p.V)
                  + (int)(rdist(rng) * (params.CR_max - params.CR_min) * p.V);
            r = std::max(1, std::min(r, p.V - 1));
            idx.build(pop[i1]); idx2.build(pop[i2]); idx3.build(pop[i3]);
            offspring.push_back(crossover(pop[i1], pop[i2], pop[i3], r, p,
                                          idx, idx2, idx3));
        }

        // Mutation offspring
        std::vector<Schedule> mutants;
        mutants.reserve(params.S);
        for (const auto& s : pop) {
            idx.build(s);
            mutants.push_back(mutate(s, p, rng, params, mr_scale, idx));
        }

        // Apply LS selectively: evaluate mutants, apply LS to worst fraction
        {
            std::vector<double> mut_scores(mutants.size());
            for (int i = 0; i < (int)mutants.size(); ++i)
                mut_scores[i] = eval_one(mutants[i]);

            int n_ls = (ls_prob > 0) ? std::max(1, (int)(ls_prob * mutants.size())) : 0;
            if (params.ls_max_per_iter > 0 && n_ls > params.ls_max_per_iter)
                n_ls = params.ls_max_per_iter;
            std::vector<int> order(mutants.size());
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + n_ls, order.end(),
                              [&](int a, int b){ return mut_scores[a] > mut_scores[b]; });

            for (int k = 0; k < n_ls; ++k) {
                int i = order[k];
                idx.build(mutants[i]);
                memetic_local_search(mutants[i], p, idx, rng, params.ls, mut_scores[i]);
            }
        }

        for (auto& m : mutants)
            offspring.push_back(std::move(m));

        // Pool: parents + offspring
        std::vector<Schedule> pool;
        pool.reserve(params.S + offspring.size());
        for (auto& s : pop)       pool.push_back(std::move(s));
        for (auto& s : offspring) pool.push_back(std::move(s));

        std::vector<double> pool_scores = eval_all(pool);
        double iter_best = *std::min_element(pool_scores.begin(), pool_scores.end());

        double prev_best = best_score;
        for (int i = 0; i < (int)pool.size(); ++i) {
            if (pool_scores[i] < best_score) {
                best_score = pool_scores[i]; best = pool[i]; stagnation_cnt = 0;
            }
        }

        pop = select(pool, pool_scores, params.S, params.elites, params.tournament, rng);
        scores = eval_all(pop);
        ++stagnation_cnt;

        // Adapt LS probability: increase on improvement, decay during stagnation
        // Key insight: LS overhead must be justified by global improvement,
        // not just per-mutant improvement
        if (best_score < prev_best) {
            // Global improvement — LS is helping, boost it
            ls_prob = std::min(params.ls_prob_max,
                               ls_prob + params.ls_adapt_rate * 3);
        } else {
            // No global improvement — gradually reduce LS to save iterations
            ls_prob = std::max(params.ls_prob_init * 0.5,
                               ls_prob - params.ls_adapt_rate * 0.5);
        }

        // Restart with diversity injection
        bool did_restart = false;
        if (stagnation_cnt >= params.stagnation) {
            int n_restart = (int)(params.restart_frac * params.S);
            std::vector<int> ord(params.S);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(),
                      [&](int a, int b){ return scores[a] > scores[b]; });
            for (int k = 0; k < n_restart; ++k)
                pop[ord[k]] = random_schedule(p, rng);
            scores = eval_all(pop);
            stagnation_cnt = 0;
            ls_prob = params.ls_prob_init;
            did_restart = true;
        }

        // Compute population diversity (sample-based for efficiency)
        double avg_div = 0;
        int n_pairs = 0;
        int sample = std::min(params.S, 10);
        for (int i = 0; i < sample; ++i)
            for (int j = i+1; j < sample; ++j) {
                avg_div += schedule_distance(pop[i], pop[j]);
                ++n_pairs;
            }
        if (n_pairs > 0) avg_div /= n_pairs;

        double iter_sec  = std::chrono::duration<double>(clk::now() - t_iter).count();
        double cumul_sec = elapsed();
        records.push_back({ iter, best_score, iter_best, iter_sec, cumul_sec,
                            did_restart, ls_prob, avg_div });

        if (verbose) {
            printf("  iter %5d | best=%10.4f | iter_best=%10.4f | ls_p=%.2f | div=%.3f | %.3fs | total=%.1fs%s\n",
                   iter, best_score, iter_best, ls_prob, avg_div,
                   iter_sec, cumul_sec, did_restart ? " [RESTART]" : "");
            fflush(stdout);
        }
    }

    return { best, best_score, (int)records.size(), elapsed(), records };
}
