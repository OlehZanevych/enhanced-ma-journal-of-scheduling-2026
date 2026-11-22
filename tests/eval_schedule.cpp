// eval_schedule.cpp — prints the C++ objective components of a schedule CSV
// (used to cross-check the C++ evaluator against scripts/reference_eval.py).
// Usage: eval_schedule <data_dir/variantK> <schedule.csv>
#include "types.h"
#include "fitness.h"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 3) { fprintf(stderr, "usage: %s <variant_dir> <schedule.csv>\n", argv[0]); return 1; }
    const std::string dir = argv[1];
    Problem p;
    {
        std::ifstream f(dir + "/meta.csv"); std::string l; std::getline(f, l); std::getline(f, l);
        char c; std::istringstream ss(l);
        ss >> p.V >> c >> p.L >> c >> p.G >> c >> p.A >> c >> p.days >> c >> p.slots;
    }
    p.req_lecturer.resize(p.V); p.req_groups.resize(p.V); p.req_freq.resize(p.V);
    {
        std::ifstream f(dir + "/requirements.csv"); std::string l; std::getline(f, l);
        while (std::getline(f, l)) {
            std::istringstream ss(l); std::string a, b, c, d;
            std::getline(ss, a, ','); std::getline(ss, b, ','); std::getline(ss, c, ','); std::getline(ss, d);
            int r = std::stoi(a); p.req_lecturer[r] = std::stoi(b);
            int fq = std::stoi(c); p.req_freq[r] = fq == 0 ? Freq::Weekly : fq == 1 ? Freq::Numerator : Freq::Denominator;
            std::istringstream gs(d); std::string t;
            while (std::getline(gs, t, ';')) if (!t.empty()) p.req_groups[r].push_back(std::stoi(t));
        }
    }
    Schedule s(p.V);
    {
        std::ifstream f(argv[2]); std::string l; std::getline(f, l);
        while (std::getline(f, l)) {
            std::istringstream ss(l); std::string a, b, c, d, e;
            std::getline(ss, a, ','); std::getline(ss, b, ','); std::getline(ss, c, ',');
            std::getline(ss, d, ','); std::getline(ss, e);
            int r = std::stoi(a);
            s[r] = {r, std::stoi(b), std::stoi(c), std::stoi(d),
                    e == "weekly" ? Freq::Weekly : e == "numerator" ? Freq::Numerator : Freq::Denominator};
        }
    }
    ScheduleIndex idx(p);
    Components c = evaluate(s, p, idx);
    printf("%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%ld,%ld,%ld\n", c.total(), c.h1, c.h2, c.h3, c.s4, c.s5,
           c.conflict_pairs, c.lec_windows, c.grp_windows);
    return 0;
}
