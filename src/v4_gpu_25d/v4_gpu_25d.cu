// v4: v3 z kernelem 2.5D.
// Profil v3 w Nsight Compute: dla n = 512 karta czytała prawie 3 razy więcej danych, niż potrzeba,
// i cały nadmiar pochodził z osi z (docs/iteracje/v3.md). Zwykły kafelek 2D w pamięci współdzielonej,
// jak w planie z M2, by tego nie usunął, dlatego blokowanie 2.5D (kernel_v4.cuh).
// Dla dużych siatek 1,3-1,7 razy szybciej niż v3, ok. 87% zmierzonego sufitu karty (docs/iteracje/v4.md).

#include <utility>

#include "cuda_utils.cuh"
#include "device_grids.cuh"
#include "driver.hpp"
#include "kernel_v4.cuh"

static DeviceGrids g_dev;

static SimResult simulate_v4(Grid& u, Grid& /*tmp*/, const Params& p) {
    print_gpu_info_once();
    const int n = p.n;
    const int zchunk = p.zchunk > 0 ? p.zchunk : V4_ZCHUNK_DEFAULT;

    // Raz: ile bloków wątków uruchamiamy i ile to „fal” na karcie (do interpretacji wyników).
    static bool printed = false;
    if (!printed) {
        printed = true;
        const dim3 g = grid_stencil_v4(n, 1, n - 1, zchunk);
        const long long blocks = static_cast<long long>(g.x) * g.y * g.z;
        std::printf("v4: kafelek %dx%d, odcinek z = %d warstw -> siatka blokow %ux%ux%u = %lld blokow (%d SM)\n",
                    V4_BLOCK_X, V4_BLOCK_Y, zchunk, g.x, g.y, g.z, blocks, gpu_sm_count());
    }

    g_dev.ensure(u.size());
    GpuTimer timer;
    SimResult res;

    // 1. CPU → GPU: warunek początkowy (raz).
    timer.start();
    CUDA_CHECK(cudaMemcpy(g_dev.a, u.ptr(), u.bytes(), cudaMemcpyHostToDevice));
    res.transfer_s += timer.stop();

    // 2. Kroki czasu – wszystko na karcie.
    float* cur = g_dev.a;
    float* nxt = g_dev.b;
    timer.start();
    for (int s = 0; s < p.steps; ++s) {
        launch_stencil_v4(cur, nxt, n, p.r, 1, n - 1, zchunk);
        std::swap(cur, nxt);
    }
    CUDA_CHECK(cudaGetLastError());
    res.compute_s = timer.stop();

    // 3. GPU → CPU: wynik końcowy (raz).
    timer.start();
    CUDA_CHECK(cudaMemcpy(u.ptr(), cur, u.bytes(), cudaMemcpyDeviceToHost));
    res.transfer_s += timer.stop();

    res.threads = 0;  // liczy GPU
    return res;
}

int main(int argc, char** argv) {
    return run_main("v4", argc, argv, simulate_v4);
}
