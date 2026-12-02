#pragma once
// Wspólny „szkielet” programu dla wszystkich wersji v0..v7.
//
// Każda wersja dostarcza tylko funkcję symulacji. Driver:
//  1. czyta parametry,
//  2. przygotowuje siatki i warunek początkowy,
//  3. uruchamia symulację (rozgrzewka + kilka mierzonych powtórzeń),
//  4. sprawdza poprawność,
//  5. wypisuje wyniki i dopisuje je do CSV.
// Dzięki temu pomiary wszystkich wersji są robione IDENTYCZNIE.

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
