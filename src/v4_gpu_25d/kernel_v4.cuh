#pragma once
// Kernel v4: blokowanie 2.5D (Micikevicius). Blok liczy kafelek x-y i przesuwa się nim wzdłuż z.
// Wartości z-1, z, z+1 swojej kolumny wątek trzyma w rejestrach, sąsiedzi w x i y idą przez pamięć
// współdzieloną, więc każdy punkt jest czytany z pamięci karty raz. Oś z dzielona na odcinki zchunk.

#include <cstddef>

// Kafelek 32 x 8 wątków, jak w v3.
constexpr int V4_BLOCK_X = 32;
constexpr int V4_BLOCK_Y = 8;
// Domyślna długość odcinka z, dobrana pomiarem (docs/iteracje/v4.md, sekcja 4.2).
constexpr int V4_ZCHUNK_DEFAULT = 32;

__global__ void stencil_v4(const float* __restrict__ u, float* __restrict__ un,
                           int n, float r, int z0, int z1, int zchunk) {
    // Bieżąca warstwa kafelka z obwódką 1 punktu.
    __shared__ float tile[V4_BLOCK_Y + 2][V4_BLOCK_X + 2];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    // +1, bo kafelki pokrywają tylko punkty wewnętrzne.
    const int x = blockIdx.x * V4_BLOCK_X + tx + 1;
    const int y = blockIdx.y * V4_BLOCK_Y + ty + 1;

    // Odcinek osi z tego bloku: od zs do ze.
    const int zs = z0 + blockIdx.z * zchunk;
    const int ze = (zs + zchunk < z1) ? zs + zchunk : z1;

    // Wątki poza siatką nic nie liczą, ale muszą przejść pętlę (inaczej __syncthreads się zawiesi).
    const bool active = (x <= n - 2) && (y <= n - 2);

    const std::size_t sy = static_cast<std::size_t>(n);
    const std::size_t sz = static_cast<std::size_t>(n) * n;
    std::size_t i = (static_cast<std::size_t>(zs) * n + y) * n + x;

    // Rejestry kolumny: u(z-1), u(z), u(z+1).
    float behind = 0.0f, cur = 0.0f, front = 0.0f;
    if (active) {
        behind = u[i - sz];
        cur    = u[i];
        front  = u[i + sz];
    }

    for (int z = zs; z < ze; ++z) {
        // u(z+2) czytamy wcześniej, żeby czekanie na pamięć nałożyło się na obliczenia.
        float next = 0.0f;
        if (active && z + 1 < ze) next = u[i + 2 * sz];

        // Bieżąca warstwa do pamięci współdzielonej, razem z obwódką.
        if (active) {
            tile[ty + 1][tx + 1] = cur;
            if (tx == 0) tile[ty + 1][0] = u[i - 1];
            if (tx == V4_BLOCK_X - 1 || x == n - 2) tile[ty + 1][tx + 2] = u[i + 1];
            if (ty == 0) tile[0][tx + 1] = u[i - sy];
            if (ty == V4_BLOCK_Y - 1 || y == n - 2) tile[ty + 2][tx + 1] = u[i + sy];
        }
        __syncthreads();

        // Wzór i kolejność dodawania jak w v0.
        if (active) {
            un[i] = cur + r * (tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                               tile[ty][tx + 1] + tile[ty + 2][tx + 1] +
                               behind + front - 6.0f * cur);
        }
        __syncthreads();

        // Przesunięcie o jedną warstwę w górę.
        behind = cur;
        cur = front;
        front = next;
        i += sz;
    }
}

// Siatka bloków dla warstw od z0 do z1; zchunk <= 0 oznacza jeden odcinek na cały zakres.
inline dim3 grid_stencil_v4(int n, int z0, int z1, int zchunk) {
    const int m = n - 2;
    if (zchunk <= 0) zchunk = z1 - z0;
    return dim3((m + V4_BLOCK_X - 1) / V4_BLOCK_X,
                (m + V4_BLOCK_Y - 1) / V4_BLOCK_Y,
                (z1 - z0 + zchunk - 1) / zchunk);
}

inline void launch_stencil_v4(const float* d_u, float* d_un, int n, float r, int z0, int z1,
                              int zchunk, cudaStream_t stream = 0) {
    if (z1 <= z0) return;
    if (zchunk <= 0) zchunk = z1 - z0;
    const dim3 block(V4_BLOCK_X, V4_BLOCK_Y, 1);
    const dim3 grid = grid_stencil_v4(n, z0, z1, zchunk);
    stencil_v4<<<grid, block, 0, stream>>>(d_u, d_un, n, r, z0, z1, zchunk);
}