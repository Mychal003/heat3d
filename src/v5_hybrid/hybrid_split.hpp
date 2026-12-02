#pragma once
// [od v5] Podział siatki między GPU i CPU wzdłuż osi z – wspólny dla wersji hybrydowych.
//
// Warstwy wewnętrzne to z = 1 .. n−2. Dzielimy je jednym cięciem w warstwie zc:
//
//     z = 0          brzeg (stałe 0)
//     z = 1 .. zc−1  GPU  (kernel v4 na zakresie [1, zc))
//     z = zc .. n−2  CPU  (kod z v2b na zakresie [zc, n−1))
//     z = n−1        brzeg (stałe 0)
//
// Wymiana po każdym kroku (w NOWEJ tablicy, tej właśnie policzonej):
//   * GPU → CPU: warstwa zc−1 (ostatnia GPU) – CPU potrzebuje jej jako sąsiada z−1 warstwy zc,
//   * CPU → GPU: warstwa zc   (pierwsza CPU) – GPU potrzebuje jej jako sąsiada z+1 warstwy zc−1.
// Jedna warstwa to n × n floatów (n = 512: 1 MB).
//
// Plik bez CUDA – używany też w teście logiki podziału bez karty graficznej.

#include <cstddef>

struct HybridSplit {
    int n = 0;   // punktów na krawędź siatki (z brzegami)
    int zc = 0;  // pierwsza warstwa CPU

    int gpu_z0() const { return 1; }
    int gpu_z1() const { return zc; }      // GPU: [1, zc)
    int cpu_z0() const { return zc; }
    int cpu_z1() const { return n - 1; }   // CPU: [zc, n−1)
    int gpu_layers() const { return zc - 1; }
    int cpu_layers() const { return n - 1 - zc; }
    bool uses_gpu() const { return gpu_layers() > 0; }
    bool uses_cpu() const { return cpu_layers() > 0; }
    bool hybrid() const { return uses_gpu() && uses_cpu(); }

    // Wymiana po kroku.
    int layer_to_host() const { return zc - 1; }
    int layer_to_device() const { return zc; }

    // Na początku GPU potrzebuje warstw [0, zc]: swoich, dolnego brzegu i sąsiada z+1 swojej ostatniej warstwy.
    int upload_z1() const { return zc + 1; }          // przesyłamy [0, upload_z1)
    // Na końcu wyniki GPU (warstwy [1, zc)) wracają do pamięci komputera.
    int download_z0() const { return 1; }
    int download_z1() const { return zc; }            // [download_z0, download_z1)

    std::size_t layer_elems() const { return static_cast<std::size_t>(n) * n; }
    std::size_t offset(int z) const { return static_cast<std::size_t>(z) * n * n; }
};

// cpu_layers – ile warstw liczy CPU (przycinane do [0, n−2]; 0 = wszystko GPU, n−2 = wszystko CPU).
inline HybridSplit make_split(int n, int cpu_layers) {
    if (cpu_layers < 0) cpu_layers = 0;
    if (cpu_layers > n - 2) cpu_layers = n - 2;
    HybridSplit s;
    s.n = n;
    s.zc = n - 1 - cpu_layers;
    return s;
}
