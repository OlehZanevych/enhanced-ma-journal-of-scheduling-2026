// test_main.cpp — correctness tests for the two-week objective, the index,
// and the local search. Build and run:
//   g++ -std=c++17 -O1 -Wall -Wextra -I src -o build/tests tests/test_main.cpp && build/tests
#include "types.h"
#include "fitness.h"
#include "local_search.h"
#include "ma.h"
#include "io.h"
#include <filesystem>
#include <fstream>
#include <cmath>
#include <cstdio>
#include <random>

static int failures = 0, checks = 0;
#define CHECK(cond, msg) do { ++checks; if (!(cond)) { ++failures; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

// One lecturer, one group, `rooms` rooms, 1 day x 6 periods.
static Problem tiny(int V, int rooms, const std::vector<Freq>& f,
                    std::vector<int> lec = {}, std::vector<std::vector<int>> grp = {}) {
    Problem p;
    p.V = V; p.L = 2; p.G = 2; p.A = rooms; p.days = 1; p.slots = 6;
    p.req_lecturer = lec.empty() ? std::vector<int>(V, 0) : lec;
    p.req_groups   = grp.empty() ? std::vector<std::vector<int>>(V, {0}) : grp;
    p.req_freq     = f;
    return p;
}
static Gene G_(int req, int slot, int room, Freq f) { return {req, 0, slot, room, f}; }

int main() {
    const Freq W = Freq::Weekly, N = Freq::Numerator, D = Freq::Denominator;

    // 1. weekly vs any coincident class sharing a resource -> conflict
    for (Freq other : {W, N, D}) {
        Problem p = tiny(2, 2, {W, other}, {0, 1}, {{0}, {1}});      // share only the room
        Schedule s = {G_(0, 0, 0, W), G_(1, 0, 0, other)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.conflict_pairs > 0, "weekly vs coincident class must conflict");
        CHECK(idx.overlap(s, 0) > 0 && idx.overlap(s, 1) > 0, "ov must be positive");
        double expect = other == W ? 50.0 : 25.0;                     // 1 pair in 2 or 1 weeks
        CHECK(near(c.h3, expect), "room conflict weight");
    }
    // 2. numerator vs denominator at the same resource/time -> no conflict
    {
        Problem p = tiny(2, 1, {N, D});
        Schedule s = {G_(0, 0, 0, N), G_(1, 0, 0, D)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.conflict_pairs == 0, "opposite parities never conflict");
        CHECK(idx.overlap(s, 0) == 0 && idx.overlap(s, 1) == 0, "ov must be zero for opposite parities");
        CHECK(near(c.total(), 0.0), "num/den sharing everything at one slot is optimal");
    }
    // 3. same-parity fortnightly coincidence -> conflict
    {
        Problem p = tiny(2, 1, {N, N});
        Schedule s = {G_(0, 0, 0, N), G_(1, 0, 0, N)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.conflict_pairs == 3, "lecturer+group+room pair in week 1");
        CHECK(near(c.h1, 75.0) && near(c.h2, 50.0) && near(c.h3, 25.0), "same-parity weights");
    }
    // 4. occupied multiset [0,0] -> zero gaps, never negative
    {
        Problem p = tiny(2, 2, {W, W});
        Schedule s = {G_(0, 0, 0, W), G_(1, 0, 1, W)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.lec_windows == 0 && c.grp_windows == 0, "duplicate slot gives zero windows");
        CHECK(c.s4 >= 0 && c.s5 >= 0, "soft parts non-negative");
    }
    // 5. numerator 0 / denominator 0 / weekly 2 -> one gap in each week
    {
        Problem p = tiny(3, 1, {N, D, W});
        Schedule s = {G_(0, 0, 0, N), G_(1, 0, 0, D), G_(2, 2, 0, W)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.conflict_pairs == 0, "no hard conflict");
        CHECK(c.lec_windows == 2 && c.grp_windows == 2, "one lecturer and one group gap per week");
        CHECK(near(c.total(), 25.0), "f = 1/2(5+5) + 1/2(20+20) = 25");
    }
    // 6. weekly 0 / numerator 1 / weekly 2 -> denominator-week gap detected
    {
        Problem p = tiny(3, 1, {W, N, W});
        Schedule s = {G_(0, 0, 0, W), G_(1, 1, 0, N), G_(2, 2, 0, W)};
        ScheduleIndex idx(p);
        Components c = evaluate(s, p, idx);
        CHECK(c.lec_windows == 1 && c.grp_windows == 1, "gap only in week 2");
        CHECK(near(c.total(), 12.5), "f = 1/2*5 + 1/2*20");
    }

    // Random instance used by the remaining tests.
    std::mt19937 rng(7);
    Problem p; p.V = 80; p.L = 10; p.G = 8; p.A = 6; p.days = 5; p.slots = 6;
    for (int i = 0; i < p.V; ++i) {
        p.req_lecturer.push_back(rng() % p.L);
        std::vector<int> g = {(int)(rng() % p.G)};
        if (rng() % 3 == 0) { int h = rng() % p.G; if (h != g[0]) g.push_back(h); }
        p.req_groups.push_back(g);
        int r = rng() % 20;
        p.req_freq.push_back(r < 13 ? W : (r < 17 ? N : D));
    }

    // 7. incremental remove/insert equals a full rebuild
    {
        Schedule s = random_schedule(p, rng);
        ScheduleIndex inc(p), full(p);
        inc.build(s);
        for (int k = 0; k < 2000; ++k) {
            int i = rng() % p.V;
            inc.remove(i, s[i]);
            s[i] = random_gene(i, p, rng);
            if (p.fortnightly(i) && rng() % 2) s[i].freq = (s[i].freq == N ? D : N);
            inc.insert(i, s[i]);
        }
        full.build(s);
        CHECK(inc.lec_cnt == full.lec_cnt && inc.grp_cnt == full.grp_cnt &&
              inc.room_cnt == full.room_cnt, "incremental counters equal rebuild");
        auto same_lists = [](std::vector<std::vector<int>> a, std::vector<std::vector<int>> b) {
            for (auto& v : a) std::sort(v.begin(), v.end());
            for (auto& v : b) std::sort(v.begin(), v.end());
            return a == b;
        };
        CHECK(same_lists(inc.lec_slot, full.lec_slot) && same_lists(inc.grp_slot, full.grp_slot) &&
              same_lists(inc.room_slot, full.room_slot), "incremental gene lists equal rebuild");
        bool same_ov = true;
        for (int i = 0; i < p.V; ++i) same_ov &= inc.overlap(s, i) == full.overlap(s, i);
        CHECK(same_ov, "incremental overlap equals rebuild");
    }

    // 8. ov(i) = 0 for all i  <=>  no conflicting pair (week-aware)
    {
        bool ok = true;
        for (int t = 0; t < 300; ++t) {
            Schedule s = random_schedule(p, rng);
            ScheduleIndex idx(p);
            Components c = evaluate(s, p, idx);
            long tot = 0; for (int i = 0; i < p.V; ++i) tot += idx.overlap(s, i);
            ok &= ((tot == 0) == (c.conflict_pairs == 0));
        }
        CHECK(ok, "overlap and global hard measure agree");
    }

    // 9. LS: periodicity preserved; result consistent; on hard-feasible input
    //    the objective never increases and feasibility is preserved.
    {
        LSParams lsp;
        bool period_ok = true, consistent = true, monotone = true, feasible_kept = true;
        int feasible_inputs = 0;
        for (int t = 0; t < 200; ++t) {
            Schedule s = random_schedule(p, rng);
            ScheduleIndex idx(p);
            double obj = objective(s, p, idx);
            memetic_local_search(s, p, idx, rng, lsp, obj);
            for (int i = 0; i < p.V; ++i)
                period_ok &= (s[i].freq == W) == !p.fortnightly(i);
            ScheduleIndex chk(p);
            Components c = evaluate(s, p, chk);
            consistent &= near(c.total(), obj);
            if (c.feasible()) {
                ++feasible_inputs;
                double before = obj;
                memetic_local_search(s, p, idx, rng, lsp, obj);
                Components c2 = evaluate(s, p, chk);
                monotone &= obj <= before + 1e-9;
                feasible_kept &= c2.feasible();
            }
        }
        CHECK(period_ok, "LS preserves weekly/fortnightly periodicity");
        CHECK(consistent, "LS returns the true objective");
        CHECK(feasible_inputs > 0, "LS produced at least one hard-feasible schedule");
        CHECK(monotone, "Phase 2 never increases f on hard-feasible schedules");
        CHECK(feasible_kept, "Phase 2 preserves hard feasibility");
        printf("  (LS reached hard feasibility from %d/200 random schedules)\n", feasible_inputs);
    }

    // 10. Genetic operators preserve periodicity.
    {
        MAParams prm;
        bool ok = true;
        ScheduleIndex i1(p), i2(p), i3(p);
        for (int t = 0; t < 100; ++t) {
            Schedule a = random_schedule(p, rng), b = random_schedule(p, rng), c = random_schedule(p, rng);
            i1.build(a); i2.build(b); i3.build(c);
            Schedule x = crossover(a, b, c, 10, p, rng, i1, i2, i3);
            Schedule y = mutate(a, p, rng, prm, 2.0, i1);
            for (int i = 0; i < p.V; ++i) {
                ok &= (x[i].freq == W) == !p.fortnightly(i);
                ok &= (y[i].freq == W) == !p.fortnightly(i);
            }
        }
        CHECK(ok, "crossover and mutation preserve periodicity");
    }

    // 11. Restart counter, archive and n_LS rule on a short adaptive run.
    {
        MAParams prm; prm.max_iter = 400; prm.adaptive = true; prm.ls_prob_init = 0.30;
        std::mt19937 r2(3);
        MAResult res = run_ma(p, prm, r2, false);
        bool nls_ok = true, restart_ok = true, mono = true, chain_ok = true;
        int prev_stag = 0;
        double prev_best = 1e300, prev_next = prm.ls_prob_init;
        for (const auto& rec : res.records) {
            int expect = rec.ls_prob_used > 0 ? std::max(1, (int)std::floor(rec.ls_prob_used * 20 + 1e-9)) : 0;
            nls_ok &= rec.n_ls == expect;
            mono &= rec.best_score <= prev_best;
            restart_ok &= rec.stagnation == (rec.improved ? 0 : prev_stag + 1);
            restart_ok &= rec.restart == (rec.stagnation >= prm.stagnation);
            chain_ok &= near(rec.ls_prob_used, prev_next);
            prev_stag = rec.restart ? 0 : rec.stagnation;
            prev_best = rec.best_score; prev_next = rec.ls_prob_next;
        }
        ScheduleIndex idx(p);
        CHECK(nls_ok, "n_LS = max(1, floor(p_LS * |M|)) with |M| = 20");
        CHECK(restart_ok, "restart after exactly 30 non-improving generations");
        CHECK(mono, "best-so-far is monotone");
        CHECK(chain_ok, "p_LS used in a generation equals the value set after the previous one");
        CHECK(near(objective(res.best, p, idx), res.best_score), "returned best matches archive");
    }

    // 12. Fallback neighbourhoods are functional: on a very tight instance
    //     (all weekly, 178 classes for 180 room-periods, heavy lecturer/group loads) N1 often fails, so the
    //     ejection chain (N2) and the SA swap (N3) must be triggered; every
    //     returned objective must still be exact.
    {
        Problem t; t.V = 178; t.L = 10; t.G = 8; t.A = 6; t.days = 5; t.slots = 6;
        std::mt19937 r3(11);
        for (int i = 0; i < t.V; ++i) {
            t.req_lecturer.push_back(i % t.L);
            t.req_groups.push_back({(int)(i % t.G)});
            t.req_freq.push_back(W);
        }
        LSParams lsp; lsp.max_depth = 3000; LSStats st;
        bool exact = true;
        for (int k = 0; k < 30; ++k) {
            Schedule s = random_schedule(t, r3);
            ScheduleIndex idx(t);
            double obj = objective(s, t, idx);
            memetic_local_search(s, t, idx, r3, lsp, obj, &st);
            ScheduleIndex chk(t);
            exact &= near(objective(s, t, chk), obj);
        }
        CHECK(exact, "objective exact after LS on tight instance");
        CHECK(st.n2_moves > 0, "ejection chain (N2) is triggered on a tight instance");
        // with the ejection chain disabled, the SA swap must take over
        LSParams lsp2 = lsp; lsp2.ejection_tries = 0; LSStats st2;
        for (int k = 0; k < 10; ++k) {
            Schedule s = random_schedule(t, r3);
            ScheduleIndex idx(t);
            double obj = objective(s, t, idx);
            memetic_local_search(s, t, idx, r3, lsp2, obj, &st2);
            ScheduleIndex chk(t);
            exact &= near(objective(s, t, chk), obj);
        }
        CHECK(st2.n3_moves > 0, "SA swap (N3) is triggered when N1 and N2 fail");
        CHECK(exact, "objective exact after LS with N3");
        printf("  (tight instance: N1=%ld N2=%ld N3=%ld moves; without N2: N3=%ld)\n",
               st.n1_moves, st.n2_moves, st.n3_moves, st2.n3_moves);
    }

    // 13. Restart: a better schedule created at a restart enters the archive.
    {
        std::mt19937 r4(5);
        std::vector<Schedule> pop;
        std::vector<double> sc;
        ScheduleIndex idx(p);
        for (int k = 0; k < 6; ++k) { pop.push_back(random_schedule(p, r4)); sc.push_back(objective(pop.back(), p, idx)); }
        Schedule best = pop[0];
        double best_score = 1e18;                         // pretend the archive is poor
        restart_worst(pop, sc, 6, p, r4, [&](const Schedule& x) { return objective(x, p, idx); },
                      best, best_score);
        double mn = *std::min_element(sc.begin(), sc.end());
        CHECK(near(best_score, mn), "restart entrant better than the archive is archived");
        CHECK(near(objective(best, p, idx), best_score), "archived restart schedule matches its score");
    }

    // 14. Tabu list: a repeated key stays tabu until its last copy expires.
    {
        TabuList t(2);
        t.add(1); t.add(1); t.add(2);          // queue [1, 2] — first copy of 1 evicted
        CHECK(t.has(1) && t.has(2), "duplicate key remains tabu while a copy is in the list");
        t.add(3);                              // queue [2, 3]
        CHECK(!t.has(1) && t.has(2) && t.has(3), "key expires with its last copy");
    }

    // 15. Phase 2 alone: the computed soft-cost change of every accepted move
    //     equals the actual change of f (random feasible schedules with
    //     fortnightly classes, several groups, same-day and cross-day moves).
    {
        LSParams repair;                       // default LS to obtain feasible inputs
        LSParams p2only; p2only.max_depth = 0; p2only.max_win_depth = 1;
        int moves = 0, cases = 0;
        bool exact = true, strict = true, feasible_kept = true;
        std::mt19937 r5(9);
        for (int t = 0; t < 300; ++t) {
            Schedule s = random_schedule(p, r5);
            ScheduleIndex idx(p);
            double obj = objective(s, p, idx);
            memetic_local_search(s, p, idx, r5, repair, obj);
            ScheduleIndex chk(p);
            if (!evaluate(s, p, chk).feasible()) continue;
            for (int rep = 0; rep < 5; ++rep) {
                LSStats st;
                const double before = obj;
                idx.build(s);
                memetic_local_search(s, p, idx, r5, p2only, obj, &st);
                ++cases;
                exact &= near(obj - before, st.phase2_delta_sum);
                if (st.phase2_moves > 0) { ++moves; strict &= obj < before; }
                feasible_kept &= evaluate(s, p, chk).feasible();
            }
        }
        CHECK(moves > 0, "Phase-2 moves were exercised");
        CHECK(exact, "Phase-2 computed delta equals the actual change of f");
        CHECK(strict, "every accepted Phase-2 move strictly decreases f");
        CHECK(feasible_kept, "Phase-2 moves preserve feasibility");
        printf("  (Phase-2 delta check: %d accepted moves in %d single-move calls)\n", moves, cases);
    }

    // 16. Strict input parsing rejects malformed instances.
    {
        namespace fs = std::filesystem;
        const fs::path dir = fs::temp_directory_path() / "uctp_io_test";
        auto write = [&](const std::string& meta, const std::string& reqs) {
            fs::create_directories(dir);
            std::ofstream(dir / "meta.csv") << "V,L,G,A,days,slots\n" << meta;
            std::ofstream(dir / "requirements.csv") << "req_id,lecturer_id,freq,group_ids\n" << reqs;
        };
        auto rejects = [&]() { try { load_problem(dir.string()); return false; } catch (const std::exception&) { return true; } };
        write("2,1,2,1,5,6\n", "0,0,0,0\n1,0,1,0;1\n");
        bool ok_valid = false;
        try { Problem q = load_problem(dir.string()); ok_valid = q.V == 2 && q.req_groups[1].size() == 2; } catch (...) {}
        CHECK(ok_valid, "valid instance is accepted");
        write("2,1,2,1,5,6\n", "0,0,0,0\n1,0,1,1;1\n");   CHECK(rejects(), "duplicate group rejected");
        write("2,1,2,1,5,6\n", "0,0,0,0\n");              CHECK(rejects(), "missing requirement rejected");
        write("2,1,2,1,5,6\n", "0,0,0,0\n1,0,1x,1\n");    CHECK(rejects(), "malformed number rejected");
        write("2;1,2,1,5,6\n", "0,0,0,0\n1,0,1,1\n");     CHECK(rejects(), "malformed meta row rejected");
        write("2,1,2,1,5,6\n", "0,0,0,0\n0,0,0,1\n");     CHECK(rejects(), "duplicate req_id rejected");
        write("2,1,2,1,5,6\n", "0,0,0,0\n1,0,0,5\n");     CHECK(rejects(), "group out of range rejected");
        fs::remove_all(dir);
    }

    // 17. Parameter validation.
    {
        MAParams bad; bad.pop_size = 2;
        bool thrown = false;
        try { validate_params(bad, p); } catch (const std::invalid_argument&) { thrown = true; }
        CHECK(thrown, "invalid population size rejected");
    }

    printf("%d/%d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
