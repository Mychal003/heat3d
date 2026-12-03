#pragma once
// Wspólny program dla wszystkich wersji. Każda wersja podaje tylko funkcję symulacji,
// a driver przygotowuje siatkę, robi rozgrzewkę i kilka pomiarów, sprawdza poprawność
// i zapisuje wynik do CSV

#include <functional>

#include "grid.hpp"
#include "params.hpp"

// Co zwraca funkcja symulacji.
struct SimResult {
    double compute_s = 0.0;   // czas samych obliczeń
    double transfer_s = 0.0;  // czas przesyłania danych CPU<->GPU (wersje GPU)
    int threads = 1;          // ile wątków CPU faktycznie liczyło
};

// Funkcja symulacji: wykonuje p.steps kroków czasu startując z `u`.
// Wynik końcowy MUSI znaleźć się w `u`. `tmp` to druga tablica (robocza).
using SimFn = std::function<SimResult(Grid& u, Grid& tmp, const Params& p)>;

int run_main(const char* version, int argc, char** argv, SimFn sim);
