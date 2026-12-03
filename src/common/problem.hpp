#pragma once
// Problem testowy i sprawdzanie poprawności.
// Sześcian [0,1]^3, brzegi równe 0, warunek początkowy sin(pi x) sin(pi y) sin(pi z).
// Dla takiego warunku znamy rozwiązanie dokładne (Langtangen [1]): kształt zostaje ten sam,
// maleje tylko amplituda. Porównujemy z dwiema amplitudami:
//  - ciągłą exp(-3 pi^2 t), różnica to błąd metody (maleje jak dx^2),
//  - dyskretną, czyli tym, co schemat powinien dać dokładnie; tu różnica to tylko zaokrąglenia float,
//    więc duży błąd oznacza pomyłkę w kodzie.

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
