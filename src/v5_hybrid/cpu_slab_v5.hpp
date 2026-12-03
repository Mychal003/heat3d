#pragma once
// Część CPU hybrydy: krok v2b dla warstw od z0 do z1. Osobny plik .cpp, bo w pliku .cu
// OpenMP i AVX2 nie byłyby włączone. Jeden krok czasu: czyta u, zapisuje un.

void cpu_step_slab_v5(const float* u, float* un, int n, float r, int z0, int z1, int block);

// Ustawia liczbę wątków OpenMP części CPU; zwraca faktyczną liczbę.
int cpu_set_threads_v5(int threads);
