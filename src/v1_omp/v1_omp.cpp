// v1: v0 rozdzielone na wiele wątków (OpenMP), każdy wątek liczy swoje warstwy z.
// Wątki tylko czytają starą tablicę, a każdy punkt nowej zapisuje jeden wątek, więc nie ma wyścigów
// Wynik identyczny z v0, pomiary w docs/iteracje/v1.md. Zmiany względem v0 oznaczone [v1].

#include <utility>

#include <omp.h>  // [v1]

#include "driver.hpp"

static void step_v1(const float* u, float* un, int n, float r) {
    const size_t sx = 1;
    const size_t sy = static_cast<size_t>(n);
    const size_t sz = static_cast<size_t>(n) * n;

    // [v1] Warstwy z dzielone między wątki, każdy dostaje równy, ciągły kawałek.
#pragma omp parallel for schedule(static)
    for (int z = 1; z < n - 1; ++z) {
        for (int y = 1; y < n - 1; ++y) {
            for (int x = 1; x < n - 1; ++x) {
                const size_t i = (static_cast<size_t>(z) * n + y) * n + x;
                un[i] = u[i] + r * (u[i - sx] + u[i + sx] +
                                    u[i - sy] + u[i + sy] +
                                    u[i - sz] + u[i + sz] - 6.0f * u[i]);
            }
        }
    }  // [v1] niejawna bariera: kolejny krok zaczyna się, gdy wszystkie wątki skończą
}

static SimResult simulate_v1(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);  // [v1] --threads T, 0 = wszystkie

    for (int s = 0; s < p.steps; ++s) {
        step_v1(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();  // [v1]
    return res;
}

int main(int argc, char** argv) {
    return run_main("v1", argc, argv, simulate_v1);
}