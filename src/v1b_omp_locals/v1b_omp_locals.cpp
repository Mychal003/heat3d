// v1b: poprawka v1, lokalne kopie parametrów pętli.
// v1 na jednym wątku było ok. 1,8 razy wolniejsze od v0. Raport kompilatora MSVC (kod 501) pokazał,
// że w regionie OpenMP parametry pętli są w każdej iteracji czytane z pamięci (docs/iteracje/v1.md).
// Każdy wątek robi więc lokalne kopie n, r i wskaźników; poza tym nic się nie zmienia.
// Wynik identyczny z v0, na jednym wątku tak szybkie jak v0 (docs/iteracje/v1b.md). Zmiany oznaczone [v1b].

#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v1b(const float* u, float* un, int n, float r) {
    // [v1b] Region równoległy osobno, żeby wewnątrz móc zrobić lokalne kopie parametrów.
#pragma omp parallel
    {
        // [v1b] Lokalne (prywatne dla wątku) kopie – kompilator wie, że nic ich nie zmieni.
        const int nn = n;
        const float rr = r;
        const float* const a = u;
        float* const b = un;
        const size_t sy = static_cast<size_t>(nn);
        const size_t sz = static_cast<size_t>(nn) * nn;
        const int last = nn - 1;

        // [v1b] Podział pracy taki sam jak w v1 (schedule(static) po osi z).
#pragma omp for schedule(static)
        for (int z = 1; z < last; ++z) {
            for (int y = 1; y < last; ++y) {
                for (int x = 1; x < last; ++x) {
                    const size_t i = (static_cast<size_t>(z) * nn + y) * nn + x;
                    b[i] = a[i] + rr * (a[i - 1] + a[i + 1] +
                                        a[i - sy] + a[i + sy] +
                                        a[i - sz] + a[i + sz] - 6.0f * a[i]);
                }
            }
        }  // niejawna bariera na końcu `omp for`
    }
}

static SimResult simulate_v1b(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    for (int s = 0; s < p.steps; ++s) {
        step_v1b(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
    return run_main("v1b", argc, argv, simulate_v1b);
}
