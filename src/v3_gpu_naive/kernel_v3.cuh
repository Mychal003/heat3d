#pragma once
// Kernel v3: każdy wątek karty liczy jeden punkt siatki (Harris [4]).
// Liczy tylko warstwy z od z0 do z1, żeby dało się go użyć w wersjach hybrydowych.

#include <cstddef>

// Blok 32 x 8 wątków; 32 wątki w osi x czytają 32 kolejne floaty jednym odczytem.
constexpr int V3_BLOCK_X = 32;
constexpr int V3_BLOCK_Y = 8;

__global__ void stencil_v3(const float* __restrict__ u, float* __restrict__ un,
                           int n, float r, int z0) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = z0 + blockIdx.z;

    // Brzegi i wątki poza siatką nic nie liczą.
    if (x < 1 || x >= n - 1 || y < 1 || y >= n - 1) return;

    const std::size_t sy = static_cast<std::size_t>(n);
    const std::size_t sz = static_cast<std::size_t>(n) * n;
    const std::size_t i = (static_cast<std::size_t>(z) * n + y) * n + x;

    // Wzór jak w v0. Różnice ok. 1e-7 względem v0 wynikają z FMA w nvcc (docs/iteracje/v3.md).
    un[i] = u[i] + r * (u[i - 1] + u[i + 1] +
                        u[i - sy] + u[i + sy] +
                        u[i - sz] + u[i + sz] - 6.0f * u[i]);
}

// Uruchomienie kernela dla warstw od z0 do z1.
inline void launch_stencil_v3(const float* d_u, float* d_un, int n, float r, int z0, int z1,
                              cudaStream_t stream = 0) {
    if (z1 <= z0) return;
    dim3 block(V3_BLOCK_X, V3_BLOCK_Y, 1);
    dim3 grid((n + V3_BLOCK_X - 1) / V3_BLOCK_X,
              (n + V3_BLOCK_Y - 1) / V3_BLOCK_Y,
              z1 - z0);
    stencil_v3<<<grid, block, 0, stream>>>(d_u, d_un, n, r, z0);
}