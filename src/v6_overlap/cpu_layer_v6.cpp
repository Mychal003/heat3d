// Jedna warstwa z policzona przez CPU, wątki dzielą się wierszami y. Lokalne kopie parametrów jak w v1b.

#include "cpu_layer_v6.hpp"

#include <cstddef>

#include <omp.h>

void cpu_step_layer_v6(const float* u, float* un, int n, float r, int z) {
#pragma omp parallel
    {
        const int nn = n;
        const float rr = r;
        const std::ptrdiff_t sy = nn;
        const std::ptrdiff_t sz = static_cast<std::ptrdiff_t>(nn) * nn;
        const int last = nn - 1;
        const std::ptrdiff_t zbase = static_cast<std::ptrdiff_t>(z) * nn;

#pragma omp for schedule(static)
        for (int y = 1; y < last; ++y) {
            const std::ptrdiff_t base = (zbase + y) * nn;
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
