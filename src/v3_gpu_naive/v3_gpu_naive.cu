// v3 – GPU, wersja podstawowa
//
// BAZA:     algorytm v0 (ten sam wzór), uruchomiony na karcie graficznej.
// PROBLEM:  gałąź CPU zakończona na v2b – ograniczeniem jest przepustowość RAM (~81% z ~44 GB/s,
//           docs/iteracje/v2b.md). Karta graficzna ma własną pamięć o kilka–kilkanaście razy
//           większej przepustowości (setki GB/s), więc dla obliczenia ograniczonego pamięcią
//           to naturalny następny krok.
// ZMIANA:   1. kernel: każdy wątek GPU liczy jeden punkt (src/v3_gpu_naive/kernel_v3.cuh, Harris [4]),
//           2. dane przesyłane na kartę RAZ przed obliczeniami i odbierane RAZ po nich – między
//              krokami czasu zamieniamy tylko wskaźniki dwóch tablic na karcie (jak w FDTD3d [7]),
//              bo przesyłanie przez PCIe jest wolne (Harris [5]),
//           3. osobny pomiar czasu obliczeń i transferów (zdarzenia CUDA).
// POPRAWNOŚĆ:
//           ten sam wzór i ta sama kolejność działań dla każdego punktu co w v0. Różnice względem v0
//           ~1e-7 pochodzą z instrukcji FMA, których nvcc używa domyślnie (MSVC na CPU nie);
//           z --fmad=false wynik jest identyczny bit w bit (sprawdzone, docs/iteracje/v3.md).
// WYNIK:    docs/iteracje/v3.md

#include <utility>

#include "cuda_utils.cuh"
#include "driver.hpp"
#include "kernel_v3.cuh"

// Tablice na karcie trzymamy między powtórzeniami pomiaru, żeby nie mierzyć za każdym razem
// rezerwowania pamięci (cudaMalloc jest wolne). Zwalniane automatycznie przy końcu programu.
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
    // Brzegi muszą być 0 w obu tablicach – kernel ich nigdy nie zapisuje.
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

    // 1. CPU → GPU: warunek początkowy (raz).
    timer.start();
    CUDA_CHECK(cudaMemcpy(d_a, u.ptr(), u.bytes(), cudaMemcpyHostToDevice));
    res.transfer_s += timer.stop();

    // 2. Kroki czasu – wszystko na karcie, bez przesyłania danych.
    float* cur = d_a;
    float* nxt = d_b;
    timer.start();
    for (int s = 0; s < p.steps; ++s) {
        launch_stencil_v3(cur, nxt, n, p.r, 1, n - 1);
        std::swap(cur, nxt);  // zamiana wskaźników na karcie – O(1), bez kopiowania
    }
    CUDA_CHECK(cudaGetLastError());  // czy kernel w ogóle dał się uruchomić
    res.compute_s = timer.stop();    // stop() czeka, aż karta skończy wszystkie kroki

    // 3. GPU → CPU: wynik końcowy (raz).
    timer.start();
    CUDA_CHECK(cudaMemcpy(u.ptr(), cur, u.bytes(), cudaMemcpyDeviceToHost));
    res.transfer_s += timer.stop();

    res.threads = 0;  // 0 = liczy GPU (wątki CPU nie biorą udziału w obliczeniach)
    return res;
}

int main(int argc, char** argv) {
    return run_main("v3", argc, argv, simulate_v3);
}
