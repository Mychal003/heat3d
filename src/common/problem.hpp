#pragma once
// Definicja problemu i sprawdzanie poprawności.
//
// Problem: sześcian [0,1]^3, alpha = 1, temperatura na brzegach = 0.
// Warunek początkowy: u(x,y,z,0) = sin(pi x) sin(pi y) sin(pi z).
//
// Dla tego warunku znamy rozwiązanie dokładne (Langtangen [1], rozdz. 3):
//   u(x,y,z,t) = A(t) * sin(pi x) sin(pi y) sin(pi z)
// czyli kształt się nie zmienia, maleje tylko amplituda A(t).
//
// Sprawdzamy dwie amplitudy:
//  * A_ciągła(t)   = exp(-3 pi^2 t)          – rozwiązanie równania różniczkowego.
//      Błąd względem niej to błąd METODY (maleje jak dx^2, gdy zagęszczamy siatkę).
//  * A_dyskretna(k) = g^k, g = 1 - 12 r sin^2(pi dx / 2)
//      – to, co schemat FTCS powinien dać DOKŁADNIE (bez zaokrągleń).
//      Błąd względem niej to tylko błąd zaokrągleń float, więc jeśli jest duży,
//      to w kodzie jest błąd (np. zły indeks sąsiada).

#include "grid.hpp"

struct ErrorStats {
    double max_abs = 0.0;  // max |różnica| po wszystkich punktach
    double rel_l2  = 0.0;  // ||różnica||_2 / ||wzorzec||_2
};

double grid_spacing(int n);                 // dx = 1/(n-1)
double time_step(int n, float r);           // dt = r * dx^2 / alpha
void   init_sine(Grid& g);                  // warunek początkowy (brzegi = 0)
double amplitude_continuous(int n, float r, int steps);
double amplitude_discrete(int n, float r, int steps);

// Porównanie siatki z  A * sin(pi x) sin(pi y) sin(pi z)
ErrorStats compare_to_mode(const Grid& g, double amplitude);
// Porównanie dwóch siatek (np. wersja vX z wersją v0)
ErrorStats compare_grids(const Grid& a, const Grid& ref);
