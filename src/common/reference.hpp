#pragma once
// Implementacja wzorcowa (referencyjna) do porównywania kolejnych wersji z v0.
//
// To ten sam algorytm co v0 (src/v0_seq) – świadomie skopiowany tutaj, żeby
// pliki wersji v0 nie musiały być zmieniane (zasada: starych wersji nie ruszamy).
// Uruchamiana opcją --check-ref: driver liczy ten sam problem wzorcem
// i porównuje wynik punkt po punkcie.

#include "grid.hpp"

void reference_simulate(Grid& u, Grid& tmp, int steps, float r);
