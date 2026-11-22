#pragma once
// io.h — strict loading of problem instances (meta.csv, requirements.csv).
// Errors are reported as std::runtime_error with the file name and line.
#include "types.h"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Parses a complete decimal integer (no trailing characters except '\r').
inline int parse_int(std::string s, const std::string& ctx) {
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
    while (!s.empty() && s.front() == ' ') s.erase(s.begin());
    if (s.empty()) throw std::runtime_error(ctx + ": empty integer field");
    size_t used = 0;
    long v;
    try { v = std::stol(s, &used, 10); }
    catch (const std::exception&) { throw std::runtime_error(ctx + ": not an integer: '" + s + "'"); }
    if (used != s.size()) throw std::runtime_error(ctx + ": not an integer: '" + s + "'");
    if (v < -2147483647L || v > 2147483647L) throw std::runtime_error(ctx + ": integer out of range");
    return (int)v;
}

inline std::vector<std::string> split(const std::string& line, char sep) {
    std::vector<std::string> out;
    std::string tok;
    std::istringstream ss(line);
    while (std::getline(ss, tok, sep)) out.push_back(tok);
    if (!line.empty() && line.back() == sep) out.push_back("");
    return out;
}

inline Problem load_problem(const std::string& dir) {
    Problem p;
    {
        const std::string fn = dir + "/meta.csv";
        std::ifstream f(fn);
        if (!f) throw std::runtime_error("cannot open " + fn);
        std::string header, line;
        if (!std::getline(f, header) || !std::getline(f, line))
            throw std::runtime_error(fn + ": expected a header and one data row");
        auto t = split(line, ',');
        if (t.size() != 6) throw std::runtime_error(fn + ":2: expected 6 comma-separated fields");
        p.V = parse_int(t[0], fn + ":2"); p.L = parse_int(t[1], fn + ":2");
        p.G = parse_int(t[2], fn + ":2"); p.A = parse_int(t[3], fn + ":2");
        p.days = parse_int(t[4], fn + ":2"); p.slots = parse_int(t[5], fn + ":2");
        if (p.V <= 0 || p.L <= 0 || p.G <= 0 || p.A <= 0 || p.days <= 0 || p.slots <= 0)
            throw std::runtime_error(fn + ": dimensions must be positive");
    }
    p.req_lecturer.assign(p.V, -1);
    p.req_groups.assign(p.V, {});
    p.req_freq.assign(p.V, Freq::Weekly);
    std::vector<char> seen(p.V, 0);
    {
        const std::string fn = dir + "/requirements.csv";
        std::ifstream f(fn);
        if (!f) throw std::runtime_error("cannot open " + fn);
        std::string line;
        std::getline(f, line);                               // header
        int lineno = 1;
        while (std::getline(f, line)) {
            ++lineno;
            if (line.empty() || line == "\r") continue;
            const std::string ctx = fn + ":" + std::to_string(lineno);
            auto t = split(line, ',');
            if (t.size() != 4) throw std::runtime_error(ctx + ": expected 4 comma-separated fields");
            const int req = parse_int(t[0], ctx), lec = parse_int(t[1], ctx), fq = parse_int(t[2], ctx);
            if (req < 0 || req >= p.V) throw std::runtime_error(ctx + ": req_id out of range");
            if (seen[req]) throw std::runtime_error(ctx + ": duplicate req_id");
            if (lec < 0 || lec >= p.L) throw std::runtime_error(ctx + ": lecturer out of range");
            if (fq < 0 || fq > 2) throw std::runtime_error(ctx + ": freq must be 0, 1 or 2");
            seen[req] = 1;
            p.req_lecturer[req] = lec;
            p.req_freq[req] = fq == 0 ? Freq::Weekly : fq == 1 ? Freq::Numerator : Freq::Denominator;
            for (const auto& tok : split(t[3], ';')) {
                if (tok.empty() || tok == "\r") continue;
                const int g = parse_int(tok, ctx);
                if (g < 0 || g >= p.G) throw std::runtime_error(ctx + ": group out of range");
                auto& gs = p.req_groups[req];
                if (std::find(gs.begin(), gs.end(), g) != gs.end())
                    throw std::runtime_error(ctx + ": duplicate group " + std::to_string(g));
                gs.push_back(g);
            }
            if (p.req_groups[req].empty()) throw std::runtime_error(ctx + ": requirement without groups");
        }
    }
    for (int i = 0; i < p.V; ++i)
        if (!seen[i]) throw std::runtime_error(dir + "/requirements.csv: missing requirement " + std::to_string(i));
    return p;
}
