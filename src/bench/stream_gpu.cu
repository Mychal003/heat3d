// Benchmark przepustowości pamięci KARTY GRAFICZNEJ w stylu STREAM (McCalpin) – odpowiednik
// src/bench/stream.cpp dla GPU.
//
// Po co: kryterium zakończenia optymalizacji (M1) to zbliżenie się do ZMIERZONEJ przepustowości
// szczytowej pamięci. Dla CPU mamy STREAM; dla karty teoretyczne 360 GB/s (RTX 3060) nie jest
// osiągalne w praktyce, więc mierzymy, ile faktycznie da się „przepompować”. To jest sufit dla v3/v4.
//
// Kernele (konwencja STREAM: liczymy tylko bajty jawnie czytane i zapisywane):
//   copy:  c[i] = a[i]               8 B na element  (najbliższy stencilowi: 1 odczyt + 1 zapis)
//   scale: b[i] = s * c[i]           8 B
//   add:   c[i] = a[i] + b[i]       12 B
//   triad: a[i] = b[i] + s * c[i]   12 B
//   d2d:   cudaMemcpy karta→karta    8 B  (kopiowanie wykonywane przez sterownik)
// Wynik: najlepszy z `reps` pomiarów (jak w STREAM), czas mierzony zdarzeniami CUDA.
//
// Użycie: bench_stream_gpu [--mb 256] [--reps 20] [--machine NAZWA] [--csv PLIK]

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "cuda_utils.cuh"

__global__ void k_copy(const float* __restrict__ a, float* __restrict__ c, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i];
}
__global__ void k_scale(float* __restrict__ b, const float* __restrict__ c, float s, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) b[i] = s * c[i];
}
__global__ void k_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                      size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
__global__ void k_triad(float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                        float s, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = b[i] + s * c[i];
}
__global__ void k_init(float* a, float* b, float* c, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.0f; }
}

int main(int argc, char** argv) {
    int mb = 256;  // rozmiar JEDNEJ tablicy w MB (musi być >> L2 karty, tu 3 MB)
    int reps = 20;
    std::string machine, csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mb") && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--machine") && i + 1 < argc) machine = argv[++i];
        else if (!std::strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else { std::fprintf(stderr, "Nieznana opcja: %s\n", argv[i]); return 1; }
    }
    if (machine.empty()) {
        const char* m = std::getenv("COMPUTERNAME");
        if (!m) m = std::getenv("HOSTNAME");
        machine = m ? m : "unknown";
    }

    // Teoretyczna przepustowość z parametrów karty: zegar pamięci × 2 (DDR) × szerokość szyny.
    int dev = 0, mem_khz = 0, bus_bits = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    const double peak_gbs = 2.0 * mem_khz * 1e3 * (bus_bits / 8.0) / 1e9;

    const size_t n = static_cast<size_t>(mb) * 1024 * 1024 / sizeof(float);
    const size_t bytes = n * sizeof(float);
    float *a = nullptr, *b = nullptr, *c = nullptr;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMalloc(&c, bytes));

    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n + threads - 1) / threads);
    k_init<<<blocks, threads>>>(a, b, c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("GPU: %s, szyna %d bit, zegar pamieci %.0f MHz -> teoretycznie %.1f GB/s\n", prop.name,
                bus_bits, mem_khz / 1e3, peak_gbs);
    std::printf("tablice: 3 x %d MB, powtorzen: %d (najlepszy wynik)\n\n", mb, reps);

    const char* names[5] = {"copy", "scale", "add", "triad", "d2d"};
    const double bytes_per[5] = {8, 8, 12, 12, 8};
    double best[5] = {1e30, 1e30, 1e30, 1e30, 1e30};
    const float s = 3.0f;
    GpuTimer t;

    for (int rep = 0; rep < reps + 1; ++rep) {  // +1: pierwszy przebieg to rozgrzewka
        double tm[5];
        t.start(); k_copy<<<blocks, threads>>>(a, c, n);     tm[0] = t.stop();
        t.start(); k_scale<<<blocks, threads>>>(b, c, s, n); tm[1] = t.stop();
        t.start(); k_add<<<blocks, threads>>>(a, b, c, n);   tm[2] = t.stop();
        t.start(); k_triad<<<blocks, threads>>>(a, b, c, s, n); tm[3] = t.stop();
        t.start(); CUDA_CHECK(cudaMemcpy(c, a, bytes, cudaMemcpyDeviceToDevice)); tm[4] = t.stop();
        CUDA_CHECK(cudaGetLastError());
        if (rep > 0)
            for (int k = 0; k < 5; ++k) best[k] = std::min(best[k], tm[k]);
    }

    double gbs[5];
    std::printf("%-6s %10s %12s\n", "test", "GB/s", "% teoret.");
    for (int k = 0; k < 5; ++k) {
        gbs[k] = bytes_per[k] * n / best[k] / 1e9;
        std::printf("%-6s %10.1f %11.0f%%\n", names[k], gbs[k], 100.0 * gbs[k] / peak_gbs);
    }
    std::printf("\nSufit dla stencila (konwencja 8 B/punkt jak w heat_v3/v4): copy = %.1f GB/s\n", gbs[0]);

    if (!csv.empty()) {
        std::ifstream probe(csv);
        const bool header = !probe.good();
        probe.close();
        std::ofstream f(csv, std::ios::app);
        if (!f) { std::fprintf(stderr, "Nie moge otworzyc %s\n", csv.c_str()); return 1; }
        if (header) f << "machine,gpu,mb,copy_gbs,scale_gbs,add_gbs,triad_gbs,d2d_gbs,peak_theoretical_gbs\n";
        f << machine << ',' << prop.name << ',' << mb;
        for (int k = 0; k < 5; ++k) f << ',' << gbs[k];
        f << ',' << peak_gbs << '\n';
        std::printf("zapisano do %s\n", csv.c_str());
    }

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    return 0;
}
