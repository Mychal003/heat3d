#pragma once
// [v6] Jedna warstwa z policzona przez CPU, z podziałem pracy między wątki po wierszach y.
//
// Po co osobna funkcja: w v6 CPU liczy najpierw SWOJĄ WARSTWĘ BRZEGOWĄ (żeby jak najszybciej wysłać ją
// na kartę), a dopiero potem resztę plastra. Kod z v5 (cpu_step_slab_v5) dzieli pracę między wątki po
// warstwach z – dla jednej warstwy pracowałby tylko jeden wątek. Tu dzielimy po wierszach y.

// Jeden krok czasu dla warstwy z: czyta `u`, zapisuje `un`.
void cpu_step_layer_v6(const float* u, float* un, int n, float r, int z);
