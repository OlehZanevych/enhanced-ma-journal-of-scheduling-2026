// generate.cpp — generates the 5 synthetic UCTP input variants
// Fixed infrastructure (rooms, days, slots), growing academic load
#include "types.h"
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <filesystem>
#include <cstdlib>

static void write_variant(int variant, int V, int L, int G, int A,
                          int days, int slots, const std::string& base_dir) {
    std::string dir = base_dir + "/variant" + std::to_string(variant);
    std::filesystem::create_directories(dir);

    std::mt19937 rng(42 + variant);
    int total_ts = days * slots; // 30

    // ── Lecturer assignment: load-balanced with realistic variance ───────
    // Target: max lecturer load ≤ 70% of timeslots
    // Use round-robin with random perturbation
    std::vector<int> lec_load(L, 0);
    std::vector<int> req_lec(V);
    int max_lec_load = (int)(0.70 * total_ts); // 21

    for (int i = 0; i < V; ++i) {
        // Pick lecturer with lowest load, with some randomness
        std::vector<int> candidates;
        int min_load = *std::min_element(lec_load.begin(), lec_load.end());
        for (int l = 0; l < L; ++l)
            if (lec_load[l] <= min_load + 2 && lec_load[l] < max_lec_load)
                candidates.push_back(l);
        if (candidates.empty()) {
            // Fallback: any lecturer under max
            for (int l = 0; l < L; ++l)
                if (lec_load[l] < max_lec_load) candidates.push_back(l);
        }
        if (candidates.empty()) {
            fprintf(stderr, "ERROR: lecturer capacity exhausted (variant %d)\n", variant);
            exit(1);
        }
        int l = candidates[rng() % candidates.size()];
        req_lec[i] = l;
        lec_load[l]++;
    }

    // ── Group assignment: load-balanced, 1-3 groups per req ─────────────
    // Target: max group load ≤ 70% of timeslots
    std::vector<int> grp_load(G, 0);
    int max_grp_load = (int)(0.70 * total_ts); // 21
    std::discrete_distribution<> ngroups_dist({55, 30, 15}); // 1, 2, or 3

    std::vector<std::vector<int>> req_groups(V);
    for (int i = 0; i < V; ++i) {
        int ng = 1 + ngroups_dist(rng);
        std::vector<int> gs;
        for (int k = 0; k < ng; ++k) {
            // Pick group with lowest load
            std::vector<int> candidates;
            int min_load = *std::min_element(grp_load.begin(), grp_load.end());
            for (int g = 0; g < G; ++g) {
                if (std::find(gs.begin(), gs.end(), g) != gs.end()) continue;
                if (grp_load[g] <= min_load + 2 && grp_load[g] < max_grp_load)
                    candidates.push_back(g);
            }
            if (candidates.empty()) break; // can't add more groups safely
            int g = candidates[rng() % candidates.size()];
            gs.push_back(g);
            grp_load[g]++;
        }
        if (gs.empty()) {
            fprintf(stderr, "ERROR: group capacity exhausted (variant %d)\n", variant);
            exit(1);
        }
        req_groups[i] = gs;
    }

    // ── Periodicity: ~65% weekly, ~35% fortnightly. For a fortnightly class
    // the file also stores an INITIAL parity (numerator : denominator =
    // 20 : 15); the solver treats parity as a decision variable.
    std::discrete_distribution<> freq_dist({65, 20, 15});
    std::vector<int> req_freq(V);
    for (int i = 0; i < V; ++i)
        req_freq[i] = freq_dist(rng);

    // --- requirements.csv ---
    {
        FILE* f = fopen((dir + "/requirements.csv").c_str(), "w");
        if (!f) { fprintf(stderr, "ERROR: cannot write %s/requirements.csv\n", dir.c_str()); exit(1); }
        fprintf(f, "req_id,lecturer_id,freq,group_ids\n");
        for (int i = 0; i < V; ++i) {
            fprintf(f, "%d,%d,%d,", i, req_lec[i], req_freq[i]);
            for (int k = 0; k < (int)req_groups[i].size(); ++k)
                fprintf(f, k ? ";%d" : "%d", req_groups[i][k]);
            fprintf(f, "\n");
        }
        fclose(f);
    }

    // --- meta.csv ---
    {
        FILE* f = fopen((dir + "/meta.csv").c_str(), "w");
        if (!f) { fprintf(stderr, "ERROR: cannot write %s/meta.csv\n", dir.c_str()); exit(1); }
        fprintf(f, "V,L,G,A,days,slots\n");
        fprintf(f, "%d,%d,%d,%d,%d,%d\n", V, L, G, A, days, slots);
        fclose(f);
    }

    // Print statistics
    int max_ll = *std::max_element(lec_load.begin(), lec_load.end());
    int max_gl = *std::max_element(grp_load.begin(), grp_load.end());
    double util = 100.0 * V / (days * slots * A);   // nominal (all weekly)
    int n_weekly = 0;
    for (int i = 0; i < V; ++i) n_weekly += req_freq[i] == 0;
    // actual mean room-period occupancy over the two-week cycle
    double util2 = 100.0 * (2.0 * n_weekly + (V - n_weekly)) / (2.0 * days * slots * A);
    printf("Variant %d: V=%-4d L=%-3d G=%-3d A=%-3d weekly=%d fortnightly=%d  "
           "nominal_util=%.0f%%  two_week_util=%.1f%%  max_lec=%d/%d(%.0f%%)  max_grp=%d/%d(%.0f%%)\n",
           variant, V, L, G, A, n_weekly, V - n_weekly, util, util2,
           max_ll, total_ts, 100.0*max_ll/total_ts,
           max_gl, total_ts, 100.0*max_gl/total_ts);
}

int main(int argc, char* argv[]) {
    std::string base_dir = (argc > 1) ? argv[1] : "data";

    struct Config { int V, L, G, A; };
    Config configs[] = {
        { 30,  8,  6,  5},   // small dept   (util=20%)
        { 60, 12, 10,  8},   // medium dept  (util=25%)
        {120, 20, 15, 10},   // large dept   (util=40%)
        {250, 35, 25, 15},   // faculty      (util=56%)
        {500, 60, 40, 20},   // university   (util=83%)
    };

    for (int k = 0; k < 5; ++k)
        write_variant(k, configs[k].V, configs[k].L, configs[k].G,
                      configs[k].A, 5, 6, base_dir);

    printf("Done. Generated 5 variants in %s/\n", base_dir.c_str());
    return 0;
}
