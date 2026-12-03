// v3: pierwsza wersja na karcie graficznej. Dane idą na kartę raz na początku i wracają raz na końcu,
// między krokami zamieniamy tylko wskaźniki (Harris [5], FDTD3d [7]). Obliczenia i transfery mierzone osobno.
// Wynik różni się od v0 o ok. 1e-7 przez FMA (docs/iteracje/v3.md).

#include <utility>

#include "cuda_utils.cuh"
#include "driver.hpp"
#include "kernel_v3.cuh"

// Tablice na karcie trzymane między pomiarami, żeby nie mierzyć cudaMalloc.
static float* d_a = nullptr;
static float* d_b = nullptr;
static size_t d_count = 0;

static void ensure_device_buffers(size_t count) {
    if (count == d_count) return;
    if (d_a) CUDA_CHECK(cudaFree(d_a));
    if (d_b) CUDA_CHECK(cudaFree(d_b));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t need = 2 * count * sizeof(float);
    if (need > free_b) {
        std::fprintf(stderr, "Za malo pamieci na karcie: potrzeba %.2f GB, wolne %.2f GB.\n",
                     need / 1073741824.0, free_b / 1073741824.0);
        std::exit(5);
    }
    CUDA_CHECK(cudaMalloc(&d_a, count * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, count * sizeof(float)));
    // Brzegi muszą być 0, kernel ich nie zapisuje.
    CUDA_CHECK(cudaMemset(d_a, 0, count * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_b, 0, count * sizeof(float)));
    d_count = count;
}

static SimResult simulate_v3(Grid& u, Grid& /*tmp*/, const Params& p) {
    print_gpu_info_once();
    const int n = p.n;
    ensure_device_buffers(u.size());
    GpuTimer timer;
    SimResult res;

    // Warunek początkowy na kartę.
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_a, u.ptr(), u.bytes(), cudaMemcpyHostToDevice));
    res.transfer_s += timer.stop();

    // Kroki czasu, wszystko na karcie.
    float* cur = d_a;
    float* nxt = d_b;
    timer.start();
    for (int s = 0; s < p.steps; ++s) {
        launch_stencil_v3(cur, nxt, n, p.r, 1, n - 1);
        std::swap(cur, nxt);
    }
    CUDA_CHECK(cudaGetLastError());
    res.compute_s = timer.stop();  // czeka, aż karta skończy

    // Wynik z powrotem do RAM.
    timer.start();
    CUDA_CHECK(cudaMemcpy(u.ptr(), cur, u.bytes(), cudaMemcpyDeviceToHost));
    res.transfer_s += timer.stop();

    res.threads = 0;  // 0 = liczy GPU
    return res;
}

int main(int argc, char** argv) {
    return run_main("v3", argc, argv, simulate_v3);
}