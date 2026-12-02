#pragma once
// Siatka 3D przechowywana jako jedna ciągła tablica floatów.
//
// Układ w pamięci: x zmienia się najszybciej, potem y, potem z.
//   indeks(x, y, z) = (z * n + y) * n + x
// Sąsiedzi punktu i:  i±1 (oś x), i±n (oś y), i±n*n (oś z).

#include <cstddef>
#include <vector>

struct Grid {
    int n;                    // liczba punktów na krawędzi sześcianu (razem z brzegami)
    std::vector<float> data;  // n*n*n wartości temperatury

    explicit Grid(int n_) : n(n_), data(static_cast<size_t>(n_) * n_ * n_, 0.0f) {}

    size_t idx(int x, int y, int z) const {
        return (static_cast<size_t>(z) * n + y) * n + x;
    }
    size_t size() const { return data.size(); }
    size_t bytes() const { return data.size() * sizeof(float); }

    float*       ptr()       { return data.data(); }
    const float* ptr() const { return data.data(); }
};
