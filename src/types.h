#pragma once
#include <vector>
#include <cstdint>

enum class Freq : uint8_t { Weekly = 0, Numerator = 1, Denominator = 2 };

struct Gene {
    int req;
    int day;
    int slot;
    int room;
    Freq freq;
};

using Schedule = std::vector<Gene>;

struct Problem {
    int V;      // number of class requirements
    int L;      // number of lecturers
    int G;      // number of student groups
    int A;      // number of rooms
    int days;
    int slots;

    std::vector<int> req_lecturer;
    std::vector<std::vector<int>> req_groups;
    std::vector<Freq> req_freq;
};
