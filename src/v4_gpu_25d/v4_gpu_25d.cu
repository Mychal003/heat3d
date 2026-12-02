// v4 – GPU, blokowanie 2.5D (pamięć współdzielona + rejestry wzdłuż osi z)
//
// BAZA:     v3 (src/v3_gpu_naive/v3_gpu_naive.cu) – ta sama obsługa danych i pomiaru czasu.
// PROBLEM:  docs/iteracje/v3.md, sekcje 4–5: dla n ≥ 384 v3 osiąga tylko 164 GB/s ef. (46% z 360 GB/s),
//           choć pamięć karty pracuje na 96% szczytu. Nsight Compute (n = 512): odczyt 1,59 GB na krok
//           zamiast 0,54 GB (2,96×) – każdy punkt jest czytany ~3 razy (jako środek, sąsiad z−1, z+1),
//           bo warstwy z nie mieszczą się w L2 karty (3 MB). Dla n = 256 – odczyt 1,03×, 290 GB/s.
//           Nadmiarowy ruch pochodzi WYŁĄCZNIE z osi z (zapis 1,00×, sąsiedzi x, y trafiają w cache).
// ZMIANA:   kernel 2.5D (src/v4_gpu_25d/kernel_v4.cuh): blok przesuwa kafelek 2D wzdłuż osi z,
//           wartości z−1, z, z+1 swojej kolumny wątek trzyma w rejestrach, bieżącą warstwę kafelka
//           w pamięci współdzielonej. Każdy punkt jest czytany z pamięci karty raz na krok.
//           Plan z M2 („pamięć współdzielona”, kafelek 2D jak u Harrisa [4]) zmieniony na podstawie
//           profilu: kafelek 2D bez przesuwania w z nie usunąłby nadmiarowego ruchu.
// OCZEKIWANIA: n ≥ 384 na poziomie małych siatek z v3 (~290 GB/s ef.), tj. ~1,75× względem v3;
//           w Nsight Compute odczyt ≈ 0,54 GB na krok dla n = 512.
// POPRAWNOŚĆ: ten sam wzór i ta sama kolejność dodawania sąsiadów co w v0; różnice ~1e-7 z FMA
//           (jak w v3), z --fmad=false identyczny bit w bit.
// WYNIK:    n ≥ 320: 1,3–1,7× względem v3, do 287 GB/s ef. = 87% sufitu karty (331 GB/s); szczegóły
//           docs/iteracje/v4.md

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
