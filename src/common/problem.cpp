#include "problem.hpp"

#include <cmath>
#include <vector>

namespace {
constexpr double PI = 3.14159265358979323846;
}

double grid_spacing(int n) { return 1.0 / (n - 1); }

double time_step(int n, float r) {
    double dx = grid_spacing(n);
    return static_cast<double>(r) * dx * dx;  // alpha = 1
}

void init_sine(Grid& g) {
    const int n = g.n;
    const double dx = grid_spacing(n);

    // sin(pi * i * dx) dla każdego indeksu – liczymy raz, a nie n^3 razy.
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i) s[i] = std::sin(PI * i * dx);
    s[0] = 0.0;
    s[n - 1] = 0.0;  // sin(pi) w liczbach zmiennoprzecinkowych to ~1e-16, nie 0

    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                g.data[g.idx(x, y, z)] = static_cast<float>(s[x] * s[y] * s[z]);
}

double amplitude_continuous(int n, float r, int steps) {
    double t = steps * time_step(n, r);
    return std::exp(-3.0 * PI * PI * t);
}

double amplitude_discrete(int n, float r, int steps) {
    double sh = std::sin(PI * grid_spacing(n) / 2.0);
    double g = 1.0 - 12.0 * static_cast<double>(r) * sh * sh;  // mnożnik na jeden krok
    return std::pow(g, steps);
}

ErrorStats compare_to_mode(const Grid& g, double amplitude) {
    const int n = g.n;
    const double dx = grid_spacing(n);
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i) s[i] = std::sin(PI * i * dx);
    s[0] = 0.0;
    s[n - 1] = 0.0;

    ErrorStats e;
    double diff2 = 0.0, ref2 = 0.0;
    for (int z = 0; z < n; ++z)
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                double ref = amplitude * s[x] * s[y] * s[z];
                double d = g.data[g.idx(x, y, z)] - ref;
                e.max_abs = std::fmax(e.max_abs, std::fabs(d));
                diff2 += d * d;
                ref2 += ref * ref;
            }
    e.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    return e;
}

ErrorStats compare_grids(const Grid& a, const Grid& ref) {
    ErrorStats e;
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = static_cast<double>(a.data[i]) - ref.data[i];
        e.max_abs = std::fmax(e.max_abs, std::fabs(d));
        diff2 += d * d;
        ref2 += static_cast<double>(ref.data[i]) * ref.data[i];
    }
    e.rel_l2 = ref2 > 0 ? std::sqrt(diff2 / ref2) : std::sqrt(diff2);
    return e;
}
