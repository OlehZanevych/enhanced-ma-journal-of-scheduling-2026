#pragma once
// types.h — timetable model shared by the generator and the solver.
#include <cstdint>
#include <vector>

// Week pattern of a class in the two-week (numerator/denominator) cycle.
//   Weekly      — held in both weeks;
//   Numerator   — fortnightly class held in the first week of the cycle;
//   Denominator — fortnightly class held in the second week of the cycle.
// Periodicity (weekly vs fortnightly) is fixed input data. For a fortnightly
// requirement the parity (Numerator/Denominator) is a decision variable; the
// value stored in the input file is only the initial parity used when random
// schedules are created (initial population and restarts).
enum class Freq : uint8_t { Weekly = 0, Numerator = 1, Denominator = 2 };

constexpr int NUM_WEEKS = 2;

// Bit mask of the weeks in which a class is held (bit 0 = week 1, bit 1 = week 2).
inline int week_mask(Freq f) {
    return f == Freq::Weekly ? 3 : (f == Freq::Numerator ? 1 : 2);
}

// Gene i always corresponds to requirement i (gene.req == i).
struct Gene {
    int  req;
    int  day;
    int  slot;
    int  room;
    Freq freq;   // Weekly, or the assigned parity of a fortnightly class
};

using Schedule = std::vector<Gene>;

struct Problem {
    int V = 0;      // number of class requirements
    int L = 0;      // number of lecturers
    int G = 0;      // number of student groups
    int A = 0;      // number of rooms
    int days = 0;   // working days per week
    int slots = 0;  // periods per day

    std::vector<int>              req_lecturer;
    std::vector<std::vector<int>> req_groups;
    std::vector<Freq>             req_freq;   // periodicity + initial parity

    bool fortnightly(int req) const { return req_freq[req] != Freq::Weekly; }
};
