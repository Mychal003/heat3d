#include "reference.hpp"

#include <utility>

void reference_simulate(Grid& u, Grid& tmp, int steps, float r) {
    const int n = u.n;
    const size_t sy = static_cast<size_t>(n);
    const size_t sz = static_cast<size_t>(n) * n;
    for (int s = 0; s < steps; ++s) {
        const float* a = u.ptr();
        float* b = tmp.ptr();
        for (int z = 1; z < n - 1; ++z)
            for (int y = 1; y < n - 1; ++y)
                for (int x = 1; x < n - 1; ++x) {
                    const size_t i = (static_cast<size_t>(z) * n + y) * n + x;
                    b[i] = a[i] + r * (a[i - 1] + a[i + 1] + a[i - sy] + a[i + sy] +
                                       a[i - sz] + a[i + sz] - 6.0f * a[i]);
                }
        std::swap(u.data, tmp.data);
    }
}
