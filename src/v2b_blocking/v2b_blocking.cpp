// v2b: v2a (AVX2) z blokowaniem pod cache w osi y.
// Przy dużych siatkach warstwy z-1 i z+1 wypadały z cache i były czytane z RAM ponownie (docs/iteracje/v2a.md).
// Liczymy siatkę pasami po B wierszy, wtedy trzy warstwy jednego wątku mieszczą się w L2 (Hager i Wellein [2]).
// B to parametr --block, domyślnie 64 (dobrane pomiarem) wynik identyczny z v0; wersja osiąga ok. 81%
// przepustowości RAM, więc na niej kończymy optymalizację CPU. Zmiany oznaczone [v2b].

#include <algorithm>
#include <cstddef>
#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v2b(const float* u, float* un, int n, float r, int block) {
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;
        const int by = block;

        // [v2b] Pętla po pasach w osi y – wykonują ją WSZYSTKIE wątki, ten sam pas naraz.
        for (int y0 = 1; y0 < last; y0 += by) {
            const int y1 = std::min(y0 + by, last);

            // [v2b] W obrębie pasa: podział warstw z między wątki, jak w v2a.
            //       Na końcu `omp for` jest bariera – następny pas zaczyna się, gdy wszyscy skończą.
#pragma omp for schedule(static)
            for (int z = 1; z < last; ++z) {
                for (int y = y0; y < y1; ++y) {   // [v2b] tylko wiersze z bieżącego pasa
                    const std::ptrdiff_t base = (static_cast<std::ptrdiff_t>(z) * nn + y) * nn;
                    const float* __restrict c  = u + base;
                    const float* __restrict ym = c - sy;
                    const float* __restrict yp = c + sy;
                    const float* __restrict zm = c - sz;
                    const float* __restrict zp = c + sz;
                    float* __restrict o = un + base;
#if defined(_MSC_VER)
#pragma loop(ivdep)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif
                    for (int x = 1; x < last; ++x) {
                        o[x] = c[x] + rr * (c[x - 1] + c[x + 1] +
                                            ym[x] + yp[x] +
                                            zm[x] + zp[x] - 6.0f * c[x]);
                    }
                }
            }
        }
    }
}

static SimResult simulate_v2b(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    const int block = p.block > 0 ? p.block : 64;  // [v2b] domyślna wysokość bloku (dobrana pomiarem)
    for (int s = 0; s < p.steps; ++s) {
        step_v2b(u.ptr(), tmp.ptr(), p.n, p.r, block);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
    return run_main("v2b", argc, argv, simulate_v2b);
}
