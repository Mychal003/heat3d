#pragma once
// Wspólne narzędzia dla wersji GPU (v3+).
//
// CUDA_CHECK – każde wywołanie CUDA zwraca kod błędu. Bez sprawdzania błąd (np. za mało pamięci
//              na karcie) przechodzi „po cichu”, a program liczy bzdury. Makro przerywa program
//              z czytelnym komunikatem: co, gdzie i dlaczego się nie udało.
// GpuTimer   – pomiar czasu na karcie za pomocą zdarzeń CUDA (cudaEvent). Wywołania CUDA są
//              asynchroniczne (CPU zleca pracę i od razu idzie dalej), więc zwykły stoper na CPU
//              mierzyłby czas zlecenia, a nie wykonania.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err_ = (call);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "BLAD CUDA: %s\n  w %s:%d\n  %s\n", #call, __FILE__, \
                         __LINE__, cudaGetErrorString(err_));                         \
            std::exit(4);                                                             \
        }                                                                             \
    } while (0)

class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(start_, s)); }
    // Czeka, aż karta dojdzie do tego miejsca, i zwraca czas w sekundach.
    double stop(cudaStream_t s = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, s));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms / 1000.0;
    }

private:
    cudaEvent_t start_, stop_;
};

// Wypisuje nazwę karty i ilość pamięci (raz, przy pierwszym użyciu).
inline void print_gpu_info_once() {
    static bool printed = false;
    if (printed) return;
    printed = true;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    std::printf("GPU: %s (compute %d.%d), pamiec: %.1f GB (wolne %.1f GB)\n", prop.name,
                prop.major, prop.minor, total_b / 1073741824.0, free_b / 1073741824.0);
}
