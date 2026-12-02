// [v5] Część CPU wersji hybrydowej – kod kroku z v2b (src/v2b_blocking/v2b_blocking.cpp),
// skopiowany (zasada: starych wersji nie ruszamy) i ograniczony do zakresu warstw [z0, z1).
// Jedyna zmiana względem v2b: granice pętli po z to z0, z1 zamiast 1, n−1 (oznaczone [v5]).

#include "cpu_slab_v5.hpp"

#include <algorithm>
#include <cstddef>

#include <omp.h>

void cpu_step_slab_v5(const float* u, float* un, int n, float r, int z0, int z1, int block) {
    if (z1 <= z0) return;
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;
        const int by = block;
        const int za = z0;  // [v5] zakres warstw części CPU
        const int zb = z1;

        for (int y0 = 1; y0 < last; y0 += by) {
            const int y1 = std::min(y0 + by, last);
#pragma omp for schedule(static)
            for (int z = za; z < zb; ++z) {  // [v5] było: z = 1 .. last
                for (int y = y0; y < y1; ++y) {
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

int cpu_set_threads_v5(int threads) {
    if (threads > 0) omp_set_num_threads(threads);
    return omp_get_max_threads();
}
