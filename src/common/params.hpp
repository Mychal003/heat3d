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
    std::string csv;      // plik CSV, do którego dopisujemy wynik (puste = nie zapisuj)
    std::string machine;  // etykieta komputera w CSV
};

Params parse_args(int argc, char** argv);
void print_usage(const char* prog);
