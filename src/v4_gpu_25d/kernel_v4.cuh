#pragma once
// Kernel v4 – blokowanie 2.5D (Micikevicius, lit. wstępna M1). Wydzielony do osobnego pliku,
// żeby wersje hybrydowe (v5+) mogły go dołączyć bez kopiowania kodu.
//
// Problem v3 (docs/iteracje/v3.md, sekcja 5): dla dużych siatek każdy punkt jest czytany z pamięci
// karty ~3 razy – jako środek, jako sąsiad z−1 i jako sąsiad z+1 – bo warstwy nie mieszczą się w L2.
//
// Pomysł: blok wątków liczy kafelek 2D w płaszczyźnie (x, y) i PRZESUWA SIĘ nim wzdłuż osi z.
// Każdy wątek odpowiada za jedną kolumnę (x, y) i trzyma w rejestrach trzy wartości swojej kolumny:
//     behind = u(z−1),  cur = u(z),  front = u(z+1).
// Po policzeniu warstwy z wartości „przesuwają się”: behind ← cur, cur ← front, a z pamięci karty
// czytamy tylko nową wartość u(z+2). Każdy punkt trafia więc z pamięci karty do rejestru RAZ.
// Sąsiedzi x±1, y±1 należą do innych wątków – dlatego bieżącą warstwę z kafelka (z obwódką
// szerokości 1, tzw. halo) wątki odkładają do pamięci współdzielonej (shared memory) bloku.
//
// Odcinki osi z: jeden blok nie musi przechodzić całej osi z. Oś z dzielimy na odcinki długości
// `zchunk` (osobne bloki: blockIdx.z). Krótsze odcinki = więcej bloków (lepsze wypełnienie karty),
// ale każdy odcinek czyta 2 dodatkowe warstwy (z0−1 i koniec+1). Dobór: pomiar, docs/iteracje/v4.md.
//
// Parametry z0, z1: kernel liczy tylko warstwy z ∈ [z0, z1) – jak v3, z myślą o hybrydzie.
// Kolejność dodawania sąsiadów jest taka sama jak w v0 (x−1, x+1, y−1, y+1, z−1, z+1), więc
// z --fmad=false wynik powinien być identyczny bit w bit z v0 (z FMA – różnice ~1e-7, jak w v3).

#include <cstddef>

// Kafelek 32 × 8 wątków – jak w v3 (32 w osi x = jeden warp czyta 32 kolejne floaty).
constexpr int V4_BLOCK_X = 32;
constexpr int V4_BLOCK_Y = 8;
// Domyślna długość odcinka osi z (gdy --zchunk nie podano). Dobrana pomiarem (przegląd Z = 8..510,
// n = 512, RTX 3060: optimum Z = 16–32; docs/iteracje/v4.md, sekcja 4.2). Początkowo było 64.
constexpr int V4_ZCHUNK_DEFAULT = 32;

__global__ void stencil_v4(const float* __restrict__ u, float* __restrict__ un,
                           int n, float r, int z0, int z1, int zchunk) {
    // Bieżąca warstwa kafelka + halo: (8 + 2) × (32 + 2) floatów = 1360 B.
    __shared__ float tile[V4_BLOCK_Y + 2][V4_BLOCK_X + 2];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    // +1: kafelki pokrywają tylko punkty wewnętrzne 1..n−2 (brzegi mają stałe 0).
    const int x = blockIdx.x * V4_BLOCK_X + tx + 1;
    const int y = blockIdx.y * V4_BLOCK_Y + ty + 1;

    // Odcinek osi z tego bloku: [zs, ze).
    const int zs = z0 + blockIdx.z * zchunk;
    const int ze = (zs + zchunk < z1) ? zs + zchunk : z1;

    // Wątki poza obszarem wewnętrznym (ostatni, niepełny kafelek) nic nie czytają ani nie zapisują,
    // ale MUSZĄ przechodzić pętlę razem z resztą bloku – inaczej __syncthreads() by się zawiesiło.
    const bool active = (x <= n - 2) && (y <= n - 2);

    const std::size_t sy = static_cast<std::size_t>(n);
    const std::size_t sz = static_cast<std::size_t>(n) * n;
    std::size_t i = (static_cast<std::size_t>(zs) * n + y) * n + x;  // punkt (x, y, zs)

    // Rejestry kolumny: u(z−1), u(z), u(z+1). zs ≥ 1 i ze ≤ n−1, więc z−1 i z+1 są w siatce.
    float behind = 0.0f, cur = 0.0f, front = 0.0f;
    if (active) {
        behind = u[i - sz];
        cur    = u[i];
        front  = u[i + sz];
    }

    for (int z = zs; z < ze; ++z) {
        // Odczyt wartości potrzebnej w NASTĘPNYM kroku pętli (u(z+2)) zlecamy jak najwcześniej,
        // żeby czas oczekiwania na pamięć nałożył się na pracę z bieżącą warstwą.
        // Warunek z+1 < ze ≤ n−1 gwarantuje, że z+2 ≤ n−1 (w siatce).
        float next = 0.0f;
        if (active && z + 1 < ze) next = u[i + 2 * sz];

        // 1. Bieżąca warstwa kafelka do pamięci współdzielonej: środek + halo.
        if (active) {
            tile[ty + 1][tx + 1] = cur;
            if (tx == 0) tile[ty + 1][0] = u[i - 1];                                  // halo x−1
            if (tx == V4_BLOCK_X - 1 || x == n - 2) tile[ty + 1][tx + 2] = u[i + 1];  // halo x+1
            if (ty == 0) tile[0][tx + 1] = u[i - sy];                                 // halo y−1
            if (ty == V4_BLOCK_Y - 1 || y == n - 2) tile[ty + 2][tx + 1] = u[i + sy]; // halo y+1
        }
        __syncthreads();  // kafelek kompletny – można czytać sąsiadów

        // 2. Ten sam wzór i ta sama kolejność dodawania co w v0.
        if (active) {
            un[i] = cur + r * (tile[ty + 1][tx] + tile[ty + 1][tx + 2] +
                               tile[ty][tx + 1] + tile[ty + 2][tx + 1] +
                               behind + front - 6.0f * cur);
        }
        __syncthreads();  // wszyscy skończyli czytać kafelek – w następnym kroku można go nadpisać

        // 3. Przesunięcie o jedną warstwę w górę osi z.
        behind = cur;
        cur = front;
        front = next;
        i += sz;
    }
}

// Uruchomienie kernela dla warstw z ∈ [z0, z1) – wspólne dla v4 i wersji hybrydowych.
// zchunk <= 0 oznacza: jeden odcinek na cały zakres (każdy blok przechodzi całe [z0, z1)).
inline dim3 grid_stencil_v4(int n, int z0, int z1, int zchunk) {
    const int m = n - 2;  // punkty wewnętrzne w osi x i y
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
