// schedule.cpp — experiment driver for the GA / memetic algorithm (UCTP).
//
// Usage: schedule <variant 0-4> <mode> <seed> [data_dir] [results_dir] [max_iter]
//   mode: 0 = ga_only      (no local search)
//         1 = ma_basic     (fixed p_LS = 0.30)
//         2 = ma_adaptive  (adaptive p_LS in [0.15, 1.00], initial 0.30)
//         3 = ma_fixed015  (fixed p_LS = 0.15)   — ablation
//         4 = ma_fixed060  (fixed p_LS = 0.60)   — ablation
//         5 = ma_fixed100  (fixed p_LS = 1.00)   — ablation
// All memetic modes use identical local-search settings, so that they differ
// only in the rule that sets p_LS.
// Outputs to <results_dir>/v<k>_<mode>/seed<seed>/ (written to seed<seed>.partial
// and renamed when complete): iterations.csv, schedule.csv, summary.csv
#include "types.h"
#include "fitness.h"
#include "ma.h"
#include "io.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <stdexcept>
#include <string>

static void fail(const std::string& msg) {
    fprintf(stderr, "ERROR: %s\n", msg.c_str());
    exit(1);
}

static std::string timestamp() {
    time_t t = time(nullptr);
    char buf[32];
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", localtime(&t));
    return buf;
}

static FILE* open_out(const std::string& path) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) fail("cannot write " + path);
    return f;
}

int main(int argc, char* argv[]) {
    if (argc < 4 || argc > 7) {
        fprintf(stderr, "Usage: %s <variant 0-4> <mode 0-5> <seed> [data_dir] [results_dir] [max_iter]\n", argv[0]);
        return 1;
    }
    int variant = 0, mode = 0, seed = 0, max_iter = 5000;
    try {
        variant  = parse_int(argv[1], "variant");
        mode     = parse_int(argv[2], "mode");
        seed     = parse_int(argv[3], "seed");
        if (argc > 6) max_iter = parse_int(argv[6], "max_iter");
    } catch (const std::exception& e) { fail(e.what()); }
    const std::string base_data    = (argc > 4) ? argv[4] : "data";
    const std::string base_results = (argc > 5) ? argv[5] : "results";
    if (variant < 0 || variant > 4 || mode < 0 || mode > 5 || max_iter <= 0 || seed < 0)
        fail("variant must be 0-4, mode 0-5, seed >= 0, max_iter > 0");

    const char* mode_names[] = {"ga_only", "ma_basic", "ma_adaptive",
                                "ma_fixed015", "ma_fixed060", "ma_fixed100"};
    const std::string mode_str = mode_names[mode];
    const std::string data_dir = base_data + "/variant" + std::to_string(variant);
    const std::string out_dir  = base_results + "/v" + std::to_string(variant) + "_" + mode_str
                               + "/seed" + std::to_string(seed);
    // Outputs are written to a temporary directory that is renamed only after
    // all files have been written and closed, so an interrupted run never
    // leaves a directory that looks complete.
    const std::string tmp_dir = out_dir + ".partial";
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    if (ec) fail("cannot create " + tmp_dir + ": " + ec.message());

    Problem p;
    try { p = load_problem(data_dir); }
    catch (const std::exception& e) { fail(e.what()); }

    MAParams prm;                       // shared GA parameters (see ma.h defaults)
    prm.max_iter = max_iter;
    // Shared LS parameters for every memetic mode (matched comparison).
    prm.ls.max_depth = 50; prm.ls.max_win_depth = 5;
    prm.ls.sa_temp_init = 10.0; prm.ls.sa_cooling = 0.92;
    prm.ls.tabu_tenure = 7; prm.ls.ejection_tries = 10;

    switch (mode) {
        case 0: prm.ls_prob_init = 0.0;  prm.adaptive = false; break;
        case 1: prm.ls_prob_init = 0.30; prm.adaptive = false; break;
        case 2: prm.ls_prob_init = 0.30; prm.adaptive = true;
                prm.ls_prob_min = 0.15; prm.ls_prob_max = 1.0;
                prm.ls_inc = 0.06; prm.ls_dec = 0.01; break;
        case 3: prm.ls_prob_init = 0.15; prm.adaptive = false; break;
        case 4: prm.ls_prob_init = 0.60; prm.adaptive = false; break;
        case 5: prm.ls_prob_init = 1.00; prm.adaptive = false; break;
    }
    try { validate_params(prm, p); }
    catch (const std::exception& e) { fail(std::string("invalid parameters: ") + e.what()); }

    printf("[%s] START variant=%d mode=%s seed=%d V=%d L=%d G=%d A=%d max_iter=%d\n",
           timestamp().c_str(), variant, mode_str.c_str(), seed, p.V, p.L, p.G, p.A, prm.max_iter);
    fflush(stdout);

    std::mt19937 rng(seed);
    MAResult res = run_ma(p, prm, rng, /*verbose=*/false);

    ScheduleIndex idx(p);
    const Components comp = evaluate(res.best, p, idx);
    if (std::abs(comp.total() - res.best_score) > 1e-6)
        fail("internal error: archived score differs from re-evaluated objective");

    {
        FILE* f = open_out(tmp_dir + "/iterations.csv");
        fprintf(f, "variant,mode,seed,iteration,best_score,iter_best_score,iter_time_sec,"
                   "cumul_time_sec,restart,improved,stagnation,ls_prob_used,n_ls,ls_prob_next,"
                   "avg_diversity,best_conflicts\n");
        for (const auto& r : res.records)
            fprintf(f, "%d,%s,%d,%d,%.4f,%.4f,%.6f,%.6f,%d,%d,%d,%.4f,%d,%.4f,%.4f,%ld\n",
                    variant, mode_str.c_str(), seed, r.iteration, r.best_score, r.iter_score,
                    r.iter_time_sec, r.cumul_time_sec, r.restart ? 1 : 0, r.improved ? 1 : 0,
                    r.stagnation, r.ls_prob_used, r.n_ls, r.ls_prob_next, r.avg_diversity,
                    r.best_conflicts);
        if (fclose(f) != 0) fail("error writing iterations.csv");
    }
    {
        FILE* f = open_out(tmp_dir + "/schedule.csv");
        fprintf(f, "req_id,day,slot,room,freq\n");
        for (const auto& g : res.best) {
            const char* fstr = g.freq == Freq::Weekly ? "weekly"
                             : g.freq == Freq::Numerator ? "numerator" : "denominator";
            fprintf(f, "%d,%d,%d,%d,%s\n", g.req, g.day, g.slot, g.room, fstr);
        }
        if (fclose(f) != 0) fail("error writing schedule.csv");
    }
    {
        FILE* f = open_out(tmp_dir + "/summary.csv");
        int restarts = 0;
        for (const auto& r : res.records) restarts += r.restart ? 1 : 0;
        const LSStats& st = res.ls_stats;
        fprintf(f, "variant,mode,seed,V,L,G,A,days,slots,max_iter,iterations_run,optimal,feasible,"
                   "initial_best_score,final_best_score,h1_lec,h2_grp,h3_room,s4_lec_win,s5_grp_win,"
                   "conflict_pairs,lec_windows,grp_windows,total_time_sec,avg_iter_time_sec,"
                   "restarts_count,ls_calls,ls_improved_calls,ls_phase1_iters,ls_n1_moves,"
                   "ls_n2_moves,ls_n3_moves,ls_phase2_runs,ls_phase2_moves\n");
        fprintf(f, "%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                   "%ld,%ld,%ld,%.6f,%.6f,%d,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld\n",
                variant, mode_str.c_str(), seed, p.V, p.L, p.G, p.A, p.days, p.slots,
                prm.max_iter, res.iterations, res.best_score == 0.0 ? 1 : 0, comp.feasible() ? 1 : 0,
                res.initial_best, res.best_score, comp.h1, comp.h2, comp.h3, comp.s4, comp.s5,
                comp.conflict_pairs, comp.lec_windows, comp.grp_windows,
                res.elapsed_sec, res.iterations > 0 ? res.elapsed_sec / res.iterations : 0.0,
                restarts, st.calls, st.improved_calls, st.phase1_iters, st.n1_moves,
                st.n2_moves, st.n3_moves, st.phase2_runs, st.phase2_moves);
        if (fclose(f) != 0) fail("error writing summary.csv");
    }
    fs::remove_all(out_dir, ec);
    fs::rename(tmp_dir, out_dir, ec);
    if (ec) fail("cannot rename " + tmp_dir + " to " + out_dir + ": " + ec.message());

    printf("[%s] DONE  variant=%d mode=%s seed=%d best=%.2f feasible=%d iters=%d time=%.2fs\n",
           timestamp().c_str(), variant, mode_str.c_str(), seed, res.best_score,
           comp.feasible() ? 1 : 0, res.iterations, res.elapsed_sec);
    fflush(stdout);
    return 0;
}
