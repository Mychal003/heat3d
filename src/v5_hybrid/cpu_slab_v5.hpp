#pragma once
// [v5] Część CPU wersji hybrydowej: krok v2b (OpenMP + AVX2 + blokowanie w osi y) ograniczony
// do warstw z ∈ [z0, z1). Osobny plik .cpp, bo kompiluje go kompilator C++ z OpenMP i AVX2
// (w pliku .cu dyrektywy OpenMP nie byłyby włączone).

// Jeden krok czasu dla warstw [z0, z1): czyta `u`, zapisuje `un`.
void cpu_step_slab_v5(const float* u, float* un, int n, float r, int z0, int z1, int block);

// Ustawia liczbę wątków OpenMP części CPU; zwraca faktyczną liczbę.
int cpu_set_threads_v5(int threads);
