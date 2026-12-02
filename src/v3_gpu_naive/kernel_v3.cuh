#pragma once
// Kernel v3 – wydzielony do osobnego pliku, żeby wersje hybrydowe (v5+) mogły go dołączyć
// bez kopiowania kodu.
//
// Kernel (funkcja __global__) to kod wykonywany na karcie przez tysiące wątków naraz.
// Tu: KAŻDY WĄTEK LICZY JEDEN PUNKT siatki (Harris [4]). Wątki są pogrupowane w bloki
// (blockDim), a bloki w siatkę bloków (gridDim). Wątek wylicza swoje współrzędne (x, y, z)
// z numeru bloku i swojego numeru w bloku.
//
// Parametry z0, z1: kernel liczy tylko warstwy z ∈ [z0, z1). W v3 to cała siatka [1, n−1),
// a w wersjach hybrydowych tylko część należąca do GPU.

#include <cstddef>

// Rozmiar bloku wątków: 32 × 8 = 256 wątków. 32 w osi x = jeden „warp” (grupa 32 wątków
// wykonujących tę samą instrukcję) czyta 32 kolejne floaty z pamięci – jeden ciągły odczyt.
constexpr int V3_BLOCK_X = 32;
constexpr int V3_BLOCK_Y = 8;

__global__ void stencil_v3(const float* __restrict__ u, float* __restrict__ un,
                           int n, float r, int z0) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = z0 + blockIdx.z;  // jedna warstwa z na „plaster” siatki bloków

    // Wątki leżące na brzegu albo poza siatką nic nie robią (brzegi mają stałe 0).
    if (x < 1 || x >= n - 1 || y < 1 || y >= n - 1) return;

    const std::size_t sy = static_cast<std::size_t>(n);
    const std::size_t sz = static_cast<std::size_t>(n) * n;
    const std::size_t i = (static_cast<std::size_t>(z) * n + y) * n + x;

    // Ten sam wzór i ta sama kolejność działań co w v0. Wynik NIE jest jednak identyczny bit w bit:
    // nvcc domyślnie łączy mnożenie z dodawaniem w jedną instrukcję FMA (a*b+c z jednym
    // zaokrągleniem zamiast dwóch), a MSVC na CPU tego nie robi. Różnice ~1e-7 (zaokrąglenia float).
    // Z --fmad=false (opcja CMake HEAT_CUDA_NO_FMA) wynik jest identyczny z v0 – docs/iteracje/v3.md.
    un[i] = u[i] + r * (u[i - 1] + u[i + 1] +
                        u[i - sy] + u[i + sy] +
                        u[i - sz] + u[i + sz] - 6.0f * u[i]);
}

// Uruchomienie kernela dla warstw z ∈ [z0, z1) – wspólne dla v3 i wersji hybrydowych.
inline void launch_stencil_v3(const float* d_u, float* d_un, int n, float r, int z0, int z1,
                              cudaStream_t stream = 0) {
    if (z1 <= z0) return;
    dim3 block(V3_BLOCK_X, V3_BLOCK_Y, 1);
    dim3 grid((n + V3_BLOCK_X - 1) / V3_BLOCK_X,
              (n + V3_BLOCK_Y - 1) / V3_BLOCK_Y,
              z1 - z0);
    stencil_v3<<<grid, block, 0, stream>>>(d_u, d_un, n, r, z0);
}
