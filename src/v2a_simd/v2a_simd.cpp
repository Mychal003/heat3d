// v2a: v1b z wektoryzacją. Kompilator nie wektoryzował najgłębszej pętli (kod 1200), bo nie wiedział,
// czy tablice się nie nakładają. __restrict i ivdep pozwalają mu liczyć kilka punktów jedną instrukcją:
// 4 w heat_v2a (SSE2), 8 w heat_v2a_avx2 (AVX2). Wynik identyczny z v0 (docs/iteracje/v2a.md).

#include <cstddef>
#include <utility>

#include <omp.h>

#include "driver.hpp"

static void step_v2a(const float* u, float* un, int n, float r) {
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;

#pragma omp for schedule(static)
        for (int z = 1; z < last; ++z) {
            for (int y = 1; y < last; ++y) {
                const std::ptrdiff_t base = (static_cast<std::ptrdiff_t>(z) * nn + y) * nn;
                // [v2a] wskaźniki na potrzebne wiersze; __restrict: tablice się nie nakładają
                const float* __restrict c  = u + base;       // (y,   z)
                const float* __restrict ym = c - sy;         // (y-1, z)
                const float* __restrict yp = c + sy;         // (y+1, z)
                const float* __restrict zm = c - sz;         // (y,   z-1)
                const float* __restrict zp = c + sz;         // (y,   z+1)
                float* __restrict o = un + base;             // wynik

                // [v2a] iteracje po x są niezależne, można je wektoryzować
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

static SimResult simulate_v2a(Grid& u, Grid& tmp, const Params& p) {
    if (p.threads > 0) omp_set_num_threads(p.threads);
    for (int s = 0; s < p.steps; ++s) {
        step_v2a(u.ptr(), tmp.ptr(), p.n, p.r);
        std::swap(u.data, tmp.data);
    }
    SimResult res;
    res.threads = omp_get_max_threads();
    return res;
}

int main(int argc, char** argv) {
#ifdef HEAT_AVX2
    return run_main("v2a_avx2", argc, argv, simulate_v2a);
#else
    return run_main("v2a", argc, argv, simulate_v2a);
#endif
}