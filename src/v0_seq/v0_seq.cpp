// v0 – wersja sekwencyjna (jeden rdzeń). Wzorzec poprawności dla wszystkich kolejnych wersji.
//
// Schemat jawny FTCS (Langtangen [1], rozdz. 3) dla równania ciepła w 3D:
//
//   u_nowe[i] = u[i] + r * ( u[x-1] + u[x+1] + u[y-1] + u[y+1] + u[z-1] + u[z+1] - 6*u[i] )
//
// gdzie r = alpha * dt / dx^2. Nowa wartość zależy TYLKO od starych wartości,
// więc używamy dwóch tablic: czytamy z `u`, piszemy do `un`, potem je zamieniamy
// (Hager & Wellein [2], algorytm Jacobiego). Brzegi nie są nigdy nadpisywane, więc
// zostają równe 0 w obu tablicach.

#include <utility>

#include "driver.hpp"

static void step_v0(const float* u, float* un, int n, float r) {
    const size_t sx = 1;                                  // odległość do sąsiada w osi x
    const size_t sy = static_cast<size_t>(n);             // ... w osi y
    const size_t sz = static_cast<size_t>(n) * n;         // ... w osi z

    // Pomijamy punkty brzegowe (indeks 0 i n-1 w każdej osi).
    for (int z = 1; z < n - 1; ++z) {
        for (int y = 1; y < n - 1; ++y) {
            for (int x = 1; x < n - 1; ++x) {
                const size_t i = (static_cast<size_t>(z) * n + y) * n + x;
                un[i] = u[i] + r * (u[i - sx] + u[i + sx] +
                                    u[i - sy] + u[i + sy] +
                                    u[i - sz] + u[i + sz] - 6.0f * u[i]);
            }
        }
    }
}

static SimResult simulate_v0(Grid& u, Grid& tmp, const Params& p) {
    for (int s = 0; s < p.steps; ++s) {
        step_v0(u.ptr(), tmp.ptr(), p.n, p.r);
        // Zamiana tablic: O(1), zamieniamy tylko wskaźniki wewnątrz std::vector.
        std::swap(u.data, tmp.data);
    }
    // Po każdej zamianie najnowszy wynik jest w `u` – tak jak wymaga driver.
    SimResult res;
    res.threads = 1;
    return res;
}

int main(int argc, char** argv) {
    return run_main("v0", argc, argv, simulate_v0);
}
