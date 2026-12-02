#pragma once
// [od v4] Dwie tablice siatki na karcie, trzymane między powtórzeniami pomiaru (cudaMalloc jest wolne,
// nie chcemy go mierzyć). To samo, co v3 robi u siebie (src/v3_gpu_naive/v3_gpu_naive.cu) –
// wydzielone tutaj, żeby v4 i wersje hybrydowe nie kopiowały kodu. v3 zostaje bez zmian.
//
// Pamięć nie jest zwalniana jawnie – zwalnia ją sterownik przy końcu programu (tak jak w v3).

#include <cstdio>
#include <cstdlib>

#include "cuda_utils.cuh"

struct DeviceGrids {
    float* a = nullptr;
    float* b = nullptr;
    size_t count = 0;

    // Rezerwuje (albo zostawia, jeśli rozmiar się nie zmienił) dwie tablice po `n` floatów,
    // wyzerowane – brzegi mają stałe 0 i kernel nigdy ich nie zapisuje.
    void ensure(size_t n) {
        if (n == count) return;
        if (a) CUDA_CHECK(cudaFree(a));
        if (b) CUDA_CHECK(cudaFree(b));
        a = b = nullptr;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        const size_t need = 2 * n * sizeof(float);
        if (need > free_b) {
            std::fprintf(stderr, "Za malo pamieci na karcie: potrzeba %.2f GB, wolne %.2f GB.\n",
                         need / 1073741824.0, free_b / 1073741824.0);
            std::exit(5);
        }
        CUDA_CHECK(cudaMalloc(&a, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&b, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(a, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(b, 0, n * sizeof(float)));
        count = n;
    }
};

// Liczba multiprocesorów (SM) karty – do wypisania wypełnienia karty blokami.
inline int gpu_sm_count() {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}
