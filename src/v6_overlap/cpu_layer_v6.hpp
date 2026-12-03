#pragma once
// W v6 CPU liczy najpierw swoją warstwę brzegową, żeby szybko wysłać ją na kartę.
// Kod z v5 dzieli pracę po warstwach z, więc przy jednej warstwie liczyłby jeden wątek;
// tutaj wątki dzielą się wierszami y. Jeden krok czasu dla warstwy z: czyta u, zapisuje un.

void cpu_step_layer_v6(const float* u, float* un, int n, float r, int z);
