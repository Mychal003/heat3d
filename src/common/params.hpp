#pragma once
// Parametry uruchomienia programu (czytane z linii poleceń).

#include <string>

struct Params {
    int n = 128;          // punktów na krawędź (z brzegami)
    int steps = 100;      // liczba kroków czasu
    float r = 0.1f;       // r = alpha*dt/dx^2, musi być <= 1/6 (stabilność, Langtangen [1])
    int reps = 3;         // liczba mierzonych powtórzeń
    int warmup = 1;       // powtórzenia „na rozgrzewkę”, nie wchodzą do wyników
    int threads = 0;      // liczba wątków CPU (0 = domyślna; v0 ignoruje)
    bool verify = true;   // czy sprawdzać poprawność po obliczeniach
    bool check_ref = false; // [od v1] porównaj wynik z implementacją wzorcową (v0)
    int block = 0;        // [od v2b] wysokość bloku w osi y (0 = domyślna wersji); trafia do etykiety wersji w CSV
    int zchunk = 0;       // [od v4] długość odcinka osi z na blok wątków GPU (0 = domyślna wersji); etykieta w CSV
    int cpu_layers = -1;  // [od v5] ile warstw z liczy CPU w hybrydzie (-1 = domyślna wersji); etykieta w CSV
    double margin = -1.0; // [od v7] zapas CPU przy automatycznym doborze podziału (-1 = domyślny); etykieta w CSV
    std::string csv;      // plik CSV, do którego dopisujemy wynik (puste = nie zapisuj)
    std::string machine;  // etykieta komputera w CSV
};

Params parse_args(int argc, char** argv);
void print_usage(const char* prog);
